# Split Inference

## Summary

A Raspberry Pi 5 runs the first layers of ResNet-18 and sends the intermediate tensor to a laptop that finishes the model. A bandit algorithm (LinUCB and forgetting variants) picks the split point as network bandwidth changes.

## Hardware

Raspberry Pi 5 with Active Cooler (hostname grocery-scanner), Fedora laptop, direct Ethernet cable between them.

## Software

PyTorch 2.15.0 and torchvision 0.29.2 on both machines (CPU build on the laptop, standard PyPI ARM build on the Pi).

## Network

- `LAPTOP_IP = "192.168.77.1"`
- `PI_IP = "192.168.77.2"`
- `ZMQ_PORT = 5555`
- `ETH_IFACE_PI = "eth0"`

## Setup

Create a venv with `python3 -m venv .venv`, activate it with `source .venv/bin/activate`, then run `pip install -r requirements-laptop.txt` on the laptop or `pip install -r requirements-pi.txt` on the Pi.

## Reproducing the figures

To be filled in.
