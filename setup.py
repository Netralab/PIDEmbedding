"""
Setup script for the protein_embeddings package.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="protein_embeddings",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Generate protein embeddings from UniProt IDs using GO terms and ProtBERT",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(exclude=["tests", "tests.*"]),
    python_requires=">=3.10,<3.13",
    install_requires=[
        "numpy>=1.21.0",
        "scikit-learn>=1.0.0",
        "requests>=2.25.0",
        "transformers>=4.45.0",
        "torch>=2.6",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "protein-embeddings=protein_embeddings.__main__:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
