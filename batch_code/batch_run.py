import pandas as pd
import os
import time
import json
import argparse
import gc
import warnings
from datetime import datetime, timedelta
from pymatgen.io.cif import CifParser, CifWriter
from pymatgen.io.ase import AseAtomsAdaptor
from ase.optimize import LBFGS, FIRE
from ase.io import write

# Suppress ASE warnings
warnings.filterwarnings("ignore", message="logm result may be inaccurate")

def load_model(model, checkpoint=None, device='cuda'):
    """Load and initialize the specified model"""
    adaptor = None
    
    try: 
        model_load_start = time.time()
        
        if model == "chgnet":
            from chgnet.model import StructOptimizer
            relaxer = StructOptimizer()
            print("CHGNet StructOptimizer Initialized")

        elif model == "m3gnet":
            from m3gnet.models import Relaxer
            relaxer = Relaxer()
            print("M3GNet Relaxer Initialized")

        elif model == "esen":
            from ase.filters import FrechetCellFilter
            from fairchem.core.common.relaxation.ase_utils import OCPCalculator
            
            if not checkpoint:
                raise ValueError("eSEN model requires checkpoint path")
                
            # Try different trainer configurations
            try:
                relaxer = OCPCalculator(checkpoint_path=checkpoint, trainer="forces")
                print(f"eSEN model loaded with 'forces' trainer")
            except Exception as e:
                print(f"Failed with 'forces' trainer: {e}")
                try:
                    relaxer = OCPCalculator(checkpoint_path=checkpoint, trainer="ocp")
                    print(f"eSEN model loaded with 'ocp' trainer")
                except Exception as e2:
                    print(f"Failed with 'ocp' trainer: {e2}")
                    relaxer = OCPCalculator(checkpoint_path=checkpoint)
                    print(f"eSEN model loaded with auto-detected trainer")
            
            adaptor = AseAtomsAdaptor()
            print(f"eSEN initialized from {checkpoint}")

        elif model == "mace":
            from ase.constraints import UnitCellFilter
            from mace.calculators import mace_mp
            relaxer = mace_mp(model="medium", device=device)
            adaptor = AseAtomsAdaptor()
            print("MACE calculator Initialized")

        elif model == "eqv2":
            from ase.filters import FrechetCellFilter
            from fairchem.core.common.relaxation.ase_utils import OCPCalculator
            
            if not checkpoint:
                raise ValueError("EquiformerV2 model requires checkpoint path")
                
            try:
                relaxer = OCPCalculator(checkpoint_path=checkpoint, trainer="forces")
                print(f"EquiformerV2 loaded with 'forces' trainer")
            except Exception as e:
                print(f"Failed with 'forces' trainer: {e}")
                relaxer = OCPCalculator(checkpoint_path=checkpoint)
                print(f"EquiformerV2 loaded with auto-detected trainer")
            
            adaptor = AseAtomsAdaptor()
            print(f"EquiformerV2 initialized from {checkpoint}")
            
        else:
            raise ValueError("Unsupported model type. Choose from 'chgnet', 'm3gnet', 'esen', 'mace', or 'eqv2'.")
    
        model_load_time = time.time() - model_load_start
        print(f"Model loaded in {format_time(model_load_time)}")
        
    except Exception as e:
        print(f"Error initializing model: {e}")
        raise e

    return relaxer, adaptor

def format_time(seconds):
    """Convert seconds to human-readable format"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"

def cleanup_memory():
    """Clean up GPU memory"""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    gc.collect()

def relax_structure(model, cif_file_path, idx, output_dir, checkpoint=None, device='cuda'):
    """
    Relax a single structure from CIF file
    
    Parameters:
    model (str): Model name
    cif_file_path (str): Path to CIF file
    idx (int): Structure index
    output_dir (str): Output directory
    checkpoint (str): Checkpoint path (for eSEN/eqV2)
    device (str): Device to use
    """
    
    # Load model
    relaxer, adaptor = load_model(model, checkpoint, device)
    
    # Record structure start time
    structure_start_time = time.time()
    
    try:
        print(f"\n{'='*70}")
        print(f"Processing structure {idx} at {datetime.now().strftime('%H:%M:%S')}")
        print(f"CIF file: {cif_file_path}")
        print(f"Model: {model}")
        print(f"Device: {device}")

        # Parse CIF file - FIXED
        parser = CifParser(cif_file_path)
        structure = parser.get_structures()[0]
        
        # Initialize variables
        initial_energy = None
        final_energy = None
        initial_energy_per_atom = None
        final_energy_per_atom = None
        energy_change = None
        final_structure = None
        optimization_method = model.upper()
        optimization_converged = False
        total_iterations = 0
        final_fmax = None
        
        # Initialize timing variables
        initial_energy_time = 0.0
        optimization_time = 0.0
        final_energy_time = 0.0
        cif_save_time = 0.0
        lbfgs_time = 0.0
        fire_time = 0.0

        if model in ["chgnet", "m3gnet"]:
            optimization_start = time.time()
            result_dict = relaxer.relax(structure, verbose=True)
            optimization_time = time.time() - optimization_start
            
            # Get relaxed structure
            final_structure = result_dict["final_structure"]
            trajectory = result_dict["trajectory"]
            
            # Get initial and final energies
            initial_energy = trajectory.energies[0]  
            final_energy = trajectory.energies[-1]   
            energy_change = final_energy - initial_energy
            
            # Calculate per-atom energies
            num_atoms = len(structure)
            initial_energy_per_atom = initial_energy / num_atoms
            final_energy_per_atom = final_energy / num_atoms
            
            # Check convergence
            optimization_converged = True
            total_iterations = len(trajectory.energies)
            
            # Get final forces if available
            if hasattr(trajectory, 'forces') and len(trajectory.forces) > 0:
                final_fmax = max(abs(trajectory.forces[-1].flatten()))

        elif model in ["esen", "mace", "eqv2"]:
            # Convert pymatgen Structure to ASE Atoms
            atoms = adaptor.get_atoms(structure)
            atoms.calc = relaxer

            # Get initial energy
            initial_energy_start = time.time()
            initial_energy = atoms.get_potential_energy()
            initial_energy_time = time.time() - initial_energy_start
            initial_energy_per_atom = initial_energy / len(atoms)

            # Strategy 1: Try LBFGS first
            print("--- Strategy 1: LBFGS optimization ---")
            lbfgs_start_time = time.time()
            atoms_relaxed = atoms.copy()
            atoms_relaxed.calc = relaxer
            
            # Use appropriate cell filter
            if model in ["esen", "eqv2"]:
                from ase.filters import FrechetCellFilter
                fcf = FrechetCellFilter(atoms_relaxed)
            else:  # mace
                from ase.constraints import UnitCellFilter
                fcf = UnitCellFilter(atoms_relaxed)
            
            fmax_target = 0.01
            
            # Create unique trajectory file path
            traj_dir = os.path.join(output_dir, "trajectories")
            os.makedirs(traj_dir, exist_ok=True)
            lbfgs_traj = os.path.join(traj_dir, f'lbfgs_{idx}.traj')
            
            dyn = LBFGS(fcf, trajectory=lbfgs_traj, maxstep=0.2)
                
            # Try LBFGS with iteration limit
            converged = dyn.run(fmax=fmax_target, steps=500)  
            lbfgs_time = time.time() - lbfgs_start_time
            lbfgs_iterations = dyn.get_number_of_steps()
            final_fmax = max(abs(atoms_relaxed.get_forces().flatten()))
            
            optimization_method = "LBFGS"
            optimization_converged = converged
            total_iterations = lbfgs_iterations
            
            if converged:
                print(f"✓ LBFGS converged in {lbfgs_iterations} iterations (fmax: {final_fmax:.4f}) [{format_time(lbfgs_time)}]")
            else:
                print(f"⚠️  LBFGS did not converge in 500 iterations (fmax: {final_fmax:.4f}) [{format_time(lbfgs_time)}]")
                
                # Strategy 2: Fallback to FIRE
                print("--- Strategy 2: FIRE fallback ---")
                try:
                    fire_start_time = time.time()
                    atoms_fire = atoms.copy()
                    atoms_fire.calc = relaxer
                    
                    if model in ["esen", "eqv2"]:
                        fcf_fire = FrechetCellFilter(atoms_fire)
                    else:
                        fcf_fire = UnitCellFilter(atoms_fire)
                    
                    fire_traj = os.path.join(traj_dir, f'fire_{idx}.traj')
                    dyn_fire = FIRE(fcf_fire, 
                                trajectory=fire_traj,
                                dt=0.1, maxstep=0.2, dtmax=1.0, Nmin=5)
                    
                    fire_converged = dyn_fire.run(fmax=fmax_target, steps=500)  
                    fire_time = time.time() - fire_start_time
                    fire_iterations = dyn_fire.get_number_of_steps()
                    
                    if fire_converged:
                        print(f"✓ FIRE converged in {fire_iterations} iterations [{format_time(fire_time)}]")
                        atoms_relaxed = atoms_fire
                        optimization_method = "FIRE"
                        optimization_converged = True
                        total_iterations = lbfgs_iterations + fire_iterations
                        final_fmax = max(abs(atoms_relaxed.get_forces().flatten()))
                    else:
                        print(f"⚠️  FIRE also did not converge in 500 iterations [{format_time(fire_time)}]")
                        fire_fmax = max(abs(atoms_fire.get_forces().flatten()))
                        if fire_fmax < final_fmax:
                            print(f"Using FIRE result (better fmax: {fire_fmax:.4f})")
                            atoms_relaxed = atoms_fire
                            optimization_method = "FIRE_partial"
                            final_fmax = fire_fmax
                        else:
                            print(f"Using LBFGS result (better fmax: {final_fmax:.4f})")
                            optimization_method = "LBFGS_partial"
                        
                        optimization_converged = False
                        total_iterations = lbfgs_iterations + fire_iterations
                        
                except Exception as fire_error:
                    fire_time = time.time() - fire_start_time if 'fire_start_time' in locals() else 0.0
                    print(f"✗ FIRE failed: {fire_error} [{format_time(fire_time)}]")
                    print("Using LBFGS partial result")
                    optimization_method = "LBFGS_partial"
                    optimization_converged = False
                    total_iterations = lbfgs_iterations

            # Calculate total optimization time
            optimization_time = lbfgs_time + fire_time
            
            # Get final energy and convert back to pymatgen structure
            final_energy_start = time.time()
            final_energy = atoms_relaxed.get_potential_energy()
            final_energy_time = time.time() - final_energy_start
            final_energy_per_atom = final_energy / len(atoms_relaxed)
            energy_change = final_energy - initial_energy
            
            # Convert final ASE atoms back to pymatgen structure
            final_structure = adaptor.get_structure(atoms_relaxed)

        # Print summary
        print(f"\nInitial composition: {structure.composition}")
        print(f"Initial lattice parameters: {structure.lattice.abc}")
        print(f"Initial energy: {initial_energy:.6f} eV ({initial_energy_per_atom:.6f} eV/atom)")
        print(f"Final energy: {final_energy:.6f} eV ({final_energy_per_atom:.6f} eV/atom)")
        print(f"Energy change: {energy_change:.6f} eV")
        print(f"Optimization method: {optimization_method}")
        print(f"Converged: {optimization_converged}")
        print(f"Total iterations: {total_iterations}")
        if final_fmax is not None:
            print(f"Final fmax: {final_fmax:.4f} eV/Å")
        print(f"Optimization time: {format_time(optimization_time)}")
        
        # Save relaxed structure as CIF file
        cif_save_start = time.time()
        relaxed_cif_filename = f"relaxed_structure_{idx}.cif"
        relaxed_cif_path = os.path.join(output_dir, relaxed_cif_filename)
        
        try:
            cif_writer = CifWriter(final_structure)
            cif_writer.write_file(relaxed_cif_path)
            cif_save_time = time.time() - cif_save_start
            print(f"Saved relaxed CIF to: {relaxed_cif_path} [{format_time(cif_save_time)}]")
        except Exception as cif_error:
            cif_save_time = time.time() - cif_save_start
            print(f"Warning: Failed to save CIF file: {cif_error} [{format_time(cif_save_time)}]")
            relaxed_cif_path = "CIF_SAVE_FAILED"
        
        # Calculate volume change
        initial_volume = structure.lattice.volume
        final_volume = final_structure.lattice.volume
        volume_change_percent = ((final_volume - initial_volume) / initial_volume) * 100
        
        # Calculate total structure time
        structure_total_time = time.time() - structure_start_time
        
        # Store results
        result_entry = {
            "index": idx,
            "composition": str(structure.composition),
            "initial_energy": initial_energy,
            "initial_energy_per_atom": initial_energy_per_atom,
            "final_energy": final_energy,
            "final_energy_per_atom": final_energy_per_atom,
            "energy_change": energy_change,
            "initial_volume": initial_volume,
            "final_volume": final_volume,
            "volume_change_percent": volume_change_percent,
            "optimization_method": optimization_method,
            "converged": optimization_converged,
            "total_iterations": total_iterations,
            "final_fmax": final_fmax,
            "relaxed_cif_file": relaxed_cif_path,
            "structure_runtime_seconds": structure_total_time,
            "structure_runtime_formatted": format_time(structure_total_time),
            "initial_energy_time_seconds": initial_energy_time,
            "optimization_time_seconds": optimization_time,
            "final_energy_time_seconds": final_energy_time,
            "cif_save_time_seconds": cif_save_time,
            "status": "success"
        }
        
        print(f"✓ Successfully relaxed structure {idx} using {optimization_method} in {format_time(structure_total_time)}")

    except Exception as e:
        structure_total_time = time.time() - structure_start_time
        print(f"✗ Error processing structure {idx}: {str(e)} [Failed after {format_time(structure_total_time)}]")
        
        result_entry = {
            'index': idx,
            'error': str(e),
            'composition': 'ERROR',
            'initial_energy': None,
            'final_energy': None,
            'final_energy_per_atom': None,
            'energy_change': None,
            'initial_volume': None,
            'final_volume': None,
            'volume_change_percent': None,
            'optimization_method': f'{model.upper()}_FAILED',
            'converged': False,
            'total_iterations': 0,
            'final_fmax': None,
            'relaxed_cif_file': None,
            'structure_runtime_seconds': structure_total_time,
            'structure_runtime_formatted': format_time(structure_total_time),
            'initial_energy_time_seconds': None,
            'optimization_time_seconds': None, 
            'final_energy_time_seconds': None,
            'cif_save_time_seconds': None,
            'status': 'error'
        }
    
    finally:
        # Clean up memory
        cleanup_memory()
    
    # Save individual result to JSON file
    result_file = os.path.join(output_dir, f"result_{idx}.json")
    with open(result_file, 'w') as f:
        json.dump(result_entry, f, indent=2, default=str)
    
    return result_entry

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Relax a single crystal structure")
    parser.add_argument("--cif_file", type=str, required=True, help="Path to CIF file")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--index", type=int, required=True, help="Structure index")
    parser.add_argument("--model", type=str, required=True, 
                       choices=["chgnet", "m3gnet", "esen", "mace", "eqv2"],
                       help="Model to use")
    parser.add_argument("--checkpoint", type=str, help="Checkpoint path (for eSEN/eqV2)")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Run relaxation
    result = relax_structure(
        model=args.model,
        cif_file_path=args.cif_file,
        idx=args.index,
        output_dir=args.output_dir,
        checkpoint=args.checkpoint,
        device=args.device
    )
    
    print(f"Structure {args.index} completed with status: {result['status']}")







