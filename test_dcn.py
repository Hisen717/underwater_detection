import torch
from torchvision.ops import DeformConv2d

print(f"torch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

dcn = DeformConv2d(3, 8, 3, 1, 1).cuda()
x = torch.randn(1, 3, 32, 32).cuda()
off = torch.zeros(1, 18, 32, 32).cuda()
mask = torch.ones(1, 9, 32, 32).cuda() * 0.5
y = dcn(x, off, mask)
print(f"DeformConv2d OK, output: {y.shape}")
