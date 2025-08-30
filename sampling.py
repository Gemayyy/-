import torch
from forward_noising import (
    get_index_from_list,
    sqrt_one_minus_alphas_cumprod,
    betas,
    posterior_variance,
    sqrt_recip_alphas,
)
import matplotlib.pyplot as plt
from dataloader1 import show_tensor_image
from unet import SimpleUnet
from tqdm import tqdm

@torch.no_grad()
def sample_timestep(model, x, t):
    """
    Calls the model to predict the noise in the image and returns
    the denoised image.
    Applies noise to this image, if we are not in the last step yet.
    """
    betas_t = get_index_from_list(betas, t, x.shape)
    sqrt_one_minus_alphas_cumprod_t = get_index_from_list(sqrt_one_minus_alphas_cumprod, t, x.shape)
    sqrt_recip_alphas_t = get_index_from_list(sqrt_recip_alphas, t, x.shape)

    # Call model (current image - noise prediction)
    model_mean = sqrt_recip_alphas_t * (x - betas_t * model(x, t) / sqrt_one_minus_alphas_cumprod_t)
    posterior_variance_t = get_index_from_list(posterior_variance, t, x.shape)

    if t == 0:
        # As pointed out by Luis Pereira (see YouTube comment)
        # The t's are offset from the t's in the paper
        return model_mean
    else:
        noise = torch.randn_like(x)
        return model_mean + torch.sqrt(posterior_variance_t) * noise


# @torch.no_grad()
# def sample_plot_image(model, device, img_size, T):
#     # Sample noise
#     img = torch.randn((1, 3, img_size, img_size), device=device)
#     plt.figure(figsize=(15, 15))
#     plt.axis("off")
#     num_images = 10
#     stepsize = int(T / num_images)

#     # Reversed iteration
#     for i in reversed(range(0, T)):
#         t = torch.tensor([i], device=device, dtype=torch.long)
#         img = sample_timestep(model, img, t)
#         img = torch.clamp(img, -1.0, 1.0)
#         if i % stepsize == 0:
#             plt.subplot(1, num_images, int(i / stepsize) + 1)
#             show_tensor_image(img.detach().cpu())
#     plt.savefig("sample.png")

@torch.no_grad()
def generate_final_image(model, device, img_size, T,idx):
    """生成最终去噪后的图像"""
    # 初始化随机噪声
    img = torch.randn((1, 3, img_size, img_size), device=device)
    
    # 反向扩散过程
    for i in reversed(range(T)):
        t = torch.tensor([i], device=device, dtype=torch.long)
        img = sample_timestep(model, img, t)
        img = torch.clamp(img, -1.0, 1.0)  # 确保数值范围
    
    # 转换为可显示的图像格式
    final_image = show_tensor_image(img.detach().cpu(), return_array=True)
    
    # 保存最终图像
    plt.imsave(f"./results/final_image_{idx}.png", final_image)
    return final_image




if __name__ == "__main__":
    img_size = 64
    T = 1000
    model = SimpleUnet()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model.load_state_dict(torch.load("trained_models/ddpm_mse_epochs_2000.pth"))
    model.to(device)
    
    for i in tqdm(range(100)):
        generate_final_image(model=model, device=device, img_size=img_size, T=T,idx=i)
