# Experiments for demosaicking multispectral images

Given a multispectral dataset, how can we learn a hybrid method for demosaicking multispectral images with multiple MultiSpectral Filter Arrays (MSFAs)?

## Installation

All the code runs in Python 3.12+ and relies on classical Python libraries (torch, matplotlib, ...).
The code is proposed uses Pytorch Lightning for convenience in training, testing and predicting.
However, it is easily possible to get only the network, which is written in pure Pytorch.
It is recommended to use a **virtual environment** and [uv](https://docs.astral.sh/uv/) to run the code.

```
git clone https://github.com/mattmull42/multispectral_demo
cd multispectral_demo
uv sync
```

We provide in `weights` the parameters from a previous training for testing purposes.

## Training

The Python script `train.py` contains all the routine to train the network.
It is highly recommended running additional trainings on a GPU.
The best weights will be saved in the `weights` directory.

## Testing

The notebook `test.ipynb` provides the tools to apply the network with the selected weights on a dataset with a given set of CFAs.
It gives the mean PSNR (in dB) and SSIM, along with their corresponding standard variations.
It also provides results on specific images and shows them.
