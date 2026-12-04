# config.py
# This file contains configuration parameters for the split inference system, including network addresses, ports, and threading settings for both the laptop and Raspberry Pi.


# Network addresses for the laptop and Raspberry Pi, including Tailscale, local network, and Ethernet addresses. The LAPTOPADDR and PIADDR are set to the Ethernet addresses for direct communication between the devices.
TAILSCALEADDRS = ("100.116.86.118", "100.108.147.83")
NETWORKADDRS   = ("192.168.1.56",   "192.168.1.58")     # home Wi-Fi; can change
ETHERNETADDRS  = ("192.168.77.1",   "192.168.77.2")

LAPTOPADDR, PIADDR = ETHERNETADDRS # can be swapped out to test other network interfaces (did not test in practice, but should work)

# Port for ZeroMQ communication between the laptop and Raspberry Pi. This port is used for sending requests and receiving responses during split inference.
ZMQ_PORT = 5555
# Threading settings for the laptop and Raspberry Pi. These settings control the number of threads used for PyTorch operations on each device, which can affect performance and latency.
ETH_IFACE_PI = "eth0"
PITORCHTHREADS = 4
LAPTOPTORCHTHREADS = 8

ALPHA = 0.1