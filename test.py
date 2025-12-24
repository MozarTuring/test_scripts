import torch

print("PyTorch CUDA compiled:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("Device count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))

x = torch.randn(1000, 1000).cuda()
print("Tensor device:", x.device)
