# !/usr/bin/python3

from pathlib import Path
from setuptools import setup, find_packages

setup(name='cellot',
      version='0.1',
      description='GeoCellFM: geometry-aware conditional flow matching for single-cell perturbation prediction',
      url='https://github.com/khan114514/GeoCellFM',
      author='Charlotte Bunne, Stefan G. Stark, khan114514',
      author_email='bunnec@ethz.ch, starks@ethz.ch, khan346820292@qq.com',
      license='BSD',
      packages=find_packages(include=['cellot', 'cellot.*']),
#       install_requires=[l.strip() for l in Path("requirements.txt").read_text("utf-8").splitlines()],
      long_description=open('README.md').read(),
      zip_safe=False,
)
