import os
import argparse
from pathlib import Path

def generate_commands(cif_dir, model, prop, output_base_dir, checkpoint=None, device="cuda", 
                     script_name="batch_run.py", start_idx=None, end_idx=None):
    """
    Generate commands for parallel crystal relaxation
    
    Parameters:
    cif_dir: Directory containing CIF files
    model: Model name (esen, chgnet, etc.)
    output_base_dir: Base output directory
    checkpoint: Checkpoint path (for eSEN/eqV2)
    device: Device to use
    script_name: Name of the relaxation script
    start_idx: Start index (optional)
    end_idx: End index (optional)
    """
    
    # Setup paths
    cif_files_dir = Path(cif_dir)
    output_dir = Path(output_base_dir) / f"{model}_{prop}_relaxed"
    commands_file = f"commands_{model}.txt"
    
    # Validate directories
    if not cif_files_dir.exists():
        print(f"Error: Directory {cif_files_dir} does not exist")
        return 0
    
    # Get CIF files
    cif_files = list(cif_files_dir.glob("structure_*.cif"))
    cif_files.sort(key=lambda x: int(x.stem.split('_')[1]))  # Sort by index
    
    if not cif_files:
        print(f"Error: No CIF files found in {cif_files_dir}")
        return 0
    
    print(f"Found {len(cif_files)} CIF files")
    
    # Filter by index range if specified
    if start_idx is not None or end_idx is not None:
        filtered_files = []
        for cif_file in cif_files:
            try:
                idx = int(cif_file.stem.split('_')[1])
                if start_idx is not None and idx < start_idx:
                    continue
                if end_idx is not None and idx >= end_idx:
                    continue
                filtered_files.append(cif_file)
            except (IndexError, ValueError):
                continue
        cif_files = filtered_files
        print(f"Filtered to {len(cif_files)} files (indices {start_idx}-{end_idx-1 if end_idx else 'end'})")
    
    # Generate commands
    valid_commands = 0
    with open(commands_file, 'w') as cmd_file:
        cmd_file.write(f"# Commands for {model} relaxation\n")
        cmd_file.write(f"# Generated on {os.popen('date').read().strip()}\n")
        cmd_file.write(f"# Total files: {len(cif_files)}\n\n")
        
        for cif_file in cif_files:
            try:
                # Extract index
                index = int(cif_file.stem.split('_')[1])
                
                # Build command
                command_parts = [
                    f"python {script_name}",
                    f"--cif_file {cif_file}",
                    f"--index {index}",
                    f"--model {model}",
                    f"--output_dir {output_dir}",
                    f"--device {device}"
                ]
                
                # Add checkpoint if needed
                if checkpoint and model in ["esen", "eqv2"]:
                    command_parts.append(f"--checkpoint {checkpoint}")
                
                command = " ".join(command_parts)
                cmd_file.write(command + "\n")
                valid_commands += 1
                
            except (IndexError, ValueError) as e:
                print(f"Warning: Could not parse {cif_file}: {e}")
                continue
    
    print(f"Generated {valid_commands} commands")
    print(f"Commands saved to: {commands_file}")
    
    # Show statistics
    if valid_commands > 0:
        with open(commands_file, 'r') as f:
            lines = [line for line in f.readlines() if not line.startswith('#') and line.strip()]
        
        print(f"\nCommand file statistics:")
        print(f"  Total commands: {len(lines)}")
        print(f"  Estimated GPU hours (2min/structure): {(len(lines) * 2 / 60)/15:.1f}h") #15 jobs at a time"

        print(f"\nFirst command:")
        print(f"  {lines[0].strip()}")
        
        if len(lines) > 1:
            print(f"Last command:")
            print(f"  {lines[-1].strip()}")
    
    return valid_commands

if __name__ == "__main__":

    '''
    example usage:
    python launcher.py --model mace --prop density 
    '''
    parser = argparse.ArgumentParser(description="Generate commands for parallel relaxation")
    parser.add_argument("--cif_dir", default="/home/mila/w/wook/scratch/ase_models/unrelaxed_density",
                       help="Directory containing CIF files")
    parser.add_argument("--model", default="esen", choices=["chgnet", "m3gnet", "esen", "mace", "eqv2"],
                       help="Model to use")
    parser.add_argument("--prop", default="density", choices=["band_gap", "bulk_modulus", "density"])
    parser.add_argument("--output_dir", default="/home/mila/w/wook/scratch/RELAX_RESULTS",
                       help="Base output directory")
    parser.add_argument("--checkpoint", help="Checkpoint path (for eSEN/eqV2)")
    parser.add_argument("--device", default="cuda", help="Device to use")
    parser.add_argument("--script_name", default="batch_run.py", help="Name of relaxation script")
    parser.add_argument("--start_idx", type=int, help="Start index")
    parser.add_argument("--end_idx", type=int, help="End index")
    
    args = parser.parse_args()
    args.output_dir = args.output_dir + f"/{args.model}"
    
    # Validate arguments
    if args.model in ["esen", "eqv2"] and not args.checkpoint:
        raise ValueError(f"{args.model} requires --checkpoint argument")
    
    generate_commands(
        cif_dir=args.cif_dir,
        model=args.model,
        prop=args.prop,
        output_base_dir=args.output_dir,
        checkpoint=args.checkpoint,
        device=args.device,
        script_name=args.script_name,
        start_idx=args.start_idx,
        end_idx=args.end_idx
    )