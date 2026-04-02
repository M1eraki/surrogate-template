#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

# System modules


# External modules

# Internal modules

from setuptools import find_packages, setup

setup(
    name='MyModel',
    packages=find_packages(
        include=['MyModel', 'MyModel.*']
    ),
    version='0.1',
    description='Surrogate modelling with PyTorch made easy.',
    author='Anonymous',
    license='MIT',
)
