"""
setup.py – allows `pip install -e .` for editable installs.
"""
from setuptools import setup, find_packages

setup(
    name            = "drowsiness_detection",
    version         = "1.0.0",
    description     = "Real-Time Driver Drowsiness Detection using Computer Vision",
    author          = "Your Name",
    python_requires = ">=3.8",
    packages        = find_packages(),
    install_requires= [
        "opencv-python>=4.8",
        "dlib>=19.24",
        "numpy>=1.24",
        "scipy>=1.11",
        "imutils>=0.5",
        "scikit-learn>=1.3",
        "filterpy>=1.4",
        "pygame>=2.5",
        "matplotlib>=3.7",
        "pandas>=2.0",
        "tqdm>=4.65",
    ],
    entry_points={
        "console_scripts": [
            "drowsiness-detect=main:main",
        ]
    },
)
