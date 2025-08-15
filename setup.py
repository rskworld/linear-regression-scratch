"""
Setup Script for Linear Regression from Scratch
---------------------------------------------
This script helps set up the project by installing required dependencies
and creating necessary directories.

Author: Molla Samser
Email: help@rskworld.in
Website: https://rskworld.in
Phone: +91 9330539277

Professional Services Available:
- Custom ML model development
- Data analysis and visualization
- Production deployment solutions
- Code optimization and consulting
- Training and workshops
"""

import os
import sys
import subprocess
import venv
import time
from pathlib import Path

def print_banner():
    """Print a professional banner with contact information."""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                  LINEAR REGRESSION FROM SCRATCH              ║
    ╠══════════════════════════════════════════════════════════════╣
    ║  Professional Machine Learning Services                      ║
    ║  Contact: help@rskworld.in | +91 9330539277                  ║
    ║  Website: https://rskworld.in                                ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)

def print_section(title):
    """Print a section header."""
    print("\n" + "="*60)
    print(f" {title.upper()} ".center(60, "="))
    print("="*60)

def create_virtual_env():
    """Create a Python virtual environment."""
    venv_dir = Path('venv')
    if not venv_dir.exists():
        print("Creating virtual environment...")
        venv.create(venv_dir, with_pip=True)
        print(f"✓ Virtual environment created at {venv_dir.absolute()}")
    else:
        print("✓ Virtual environment already exists.")
    return venv_dir

def install_requirements(venv_dir):
    """Install required packages using pip."""
    pip_executable = venv_dir / 'Scripts' / 'pip.exe' if os.name == 'nt' else venv_dir / 'bin' / 'pip'
    
    print("\nInstalling required packages...")
    try:
        subprocess.check_call([str(pip_executable), 'install', '--upgrade', 'pip'])
        subprocess.check_call([str(pip_executable), 'install', '-r', 'requirements.txt'])
        print("✓ All packages installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"✗ Error installing packages: {e}")
        return False
    return True

def create_directories():
    """Create necessary directories for the project."""
    directories = ['data', 'images']
    for dir_name in directories:
        dir_path = Path(dir_name)
        dir_path.mkdir(exist_ok=True)
        print(f"✓ Created directory: {dir_path}")

def display_contact_info():
    """Display professional contact information."""
    print_section("Professional Services")
    print("\nFor custom implementations, consulting, or support:")
    print("\nContact:")
    print("  Molla Samser")
    print("  Email: help@rskworld.in")
    print("  Website: https://rskworld.in")
    print("  Phone/WhatsApp: +91 9330539277")
    print("  Business Hours: 10:00 AM - 7:00 PM IST (Monday-Saturday)")
    
    print("\nServices:")
    print("  • Custom ML model development")
    print("  • Data analysis and visualization")
    print("  • Production deployment solutions")
    print("  • Code optimization and consulting")
    print("  • Training and workshops")
    print("\n" + "-"*60)
    print("  Visit https://rskworld.in for more information")
    print("-"*60)

def main():
    # Display banner
    print_banner()
    
    # Create necessary directories
    print_section("Project Setup")
    create_directories()
    
    # Create virtual environment
    print("\nSetting up virtual environment...")
    venv_dir = create_virtual_env()
    
    # Install requirements
    print("\nInstalling dependencies...")
    if not install_requirements(venv_dir):
        print("\n⚠️ Some dependencies failed to install. Please check the error messages above.")
    
    # Display completion message
    print_section("Setup Complete")
    print("\n✅ Project setup completed successfully!")
    
    # Display next steps
    print("\nNext steps:")
    print("1. Activate the virtual environment:")
    if os.name == 'nt':  # Windows
        print("   .\\venv\\Scripts\\activate")
    else:  # Unix/Linux/Mac
        print("   source venv/bin/activate")
    
    print("\n2. Start Jupyter Notebook:")
    print("   jupyter notebook")
    
    # Display contact information
    display_contact_info()
    
    # Pause before exiting (for Windows)
    if os.name == 'nt':
        input("\nPress Enter to exit...")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nSetup was interrupted by the user.")
        sys.exit(1)
