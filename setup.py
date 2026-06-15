from setuptools import setup, find_packages
setup(name="sippylab_analysis", version="1.0.0",
      packages=find_packages(),
      install_requires=["numpy", "pandas", "scipy", "matplotlib", "seaborn", "h5py", "packaging"])
