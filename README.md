# mlip-neuraldft

## About the code

This repository contains code to train and perform neural density functional theory calculations in a framework for ab initio multiscale modeling of liquids.

## Citation

Please find the associated paper with the code:


***A. T. Bui, S. J. Cox, **"A unified machine learning framework for ab initio multiscale modeling of liquids"**, Proc. Natl. Acad. Sci. U. S. A. **120** (30), e2610049123 (2026)***

Links to: [arXiv:2603.20493](
https://doi.org/10.48550/arXiv.2603.20493) | [Proc. Natl. Acad. Sci. U. S. A.](https://doi.org/10.1073/pnas.2610049123)



## Contents
* `cDFT-training`: Code for latent training of neural density functional of fluids
* `cDFT-models`:  Neural density functionals trained 
* `cdft-analysis`: Example cDFT calculation for structure and thermodynamics of fluids


## Training data

Raw training data of the ML models are deposited on [Zenodo](https://zenodo.org/records/21245362).


## Installation

You can clone the repository with:
```sh
git clone https://github.com/annatbui/mlip-neuraldft.git
```

For training and evaluating the model, *TensorFlow/Keras* is used. Performance is better with a GPU.
To create a *conda* environment containing the required packages 

```sh
conda env create -f environment.yml
```



## License

This code is licensed under the GNU License - see the LICENSE file for details.




