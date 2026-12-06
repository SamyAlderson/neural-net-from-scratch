"""setup.py - Module by Samy Alderson.

from setuptools import setup, find_packages

setup(
    name='neural-net-from-scratch',
    version='1.0',
    packages=find_packages('src'),
    package_dir={'': 'src'},
    url='https://github.com/SamyAlderson/neural-net-from-scratch',
    author='Samy Alderson',
    author_email='samy.alderson@example.com',
    classifiers=[
        'Development Status :: 5 - Production/Stable',
        'Intended Audience :: Developers',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
    ],
    install_requires=[],
    python_requires='>=3.7',
    project_urls={
        'Documentation': 'https://github.com/SamyAlderson/neural-net-from-scratch',
        'Source': 'https://github.com/SamyAlderson/neural-net-from-scratch',
    }
)