
import torch
import torch.optim as optim
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt

#配置参数
CONTENT_IMAGE_PATH = "conten.png"
STYLE_IMAGE_PATH = "style.png"
OUTPUT_IMAGE_PATH = "output9.jpg"    # 生成图片保存路径
IMAGE_SIZE = 512           # 图片尺寸
STEPS = 300# 迭代次数
CONTENT_WEIGHT =0.5             # 内容权重
STYLE_WEIGHT = 3e6          # 风格权重
TV_WEIGHT = 5e-2                  # 总变差权重（平滑）

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

immean = [0.485, 0.456, 0.406]
imstd  = [0.229, 0.224, 0.225]

def load_image(image_path, size=IMAGE_SIZE):
    img = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=immean, std=imstd)
    ])
    tensor = transform(img).unsqueeze(0)
    return tensor.to(device)

vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features.to(device).eval()

for param in vgg.parameters():
    param.requires_grad_(False)

def tensor_to_image(tensor):
    transform = transforms.Compose([
        transforms.Normalize(mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
                             std=[1/0.229, 1/0.224, 1/0.225]),
        transforms.ToPILImage()
    ])
    return transform(tensor.squeeze(0))
def gram_matrix(features):
    b, c, h, w = features.size()
    features = features.view(b, c, h * w)
    gram = torch.bmm(features, features.transpose(1, 2))
    return gram / (c * h * w)

def content_loss(gen_feat, content_feat):
    return torch.mean((gen_feat - content_feat) ** 2)

def style_loss(gen_gram, style_gram):
    return torch.mean((gen_gram - style_gram) ** 2)


CONTENT_LAYERS_IDX = [21]  # conv4_2 常用于内容
STYLE_LAYERS_IDX = [0, 5, 10, 19, 28]  # 多层用于风格

def get_features(x, model, layers_idx):

    features = {}
    out = x
    for i, layer in enumerate(model):
        out = layer(out)
        if i in layers_idx:
            features[i] = out
    return features

content_image = load_image(CONTENT_IMAGE_PATH)
style_image = load_image(STYLE_IMAGE_PATH)
generated_image = content_image.clone().requires_grad_(True).to(device)
content_feats = get_features(content_image, vgg, CONTENT_LAYERS_IDX)
style_feats = get_features(style_image, vgg, STYLE_LAYERS_IDX)
style_grams = {idx: gram_matrix(style_feats[idx]) for idx in STYLE_LAYERS_IDX}

optimizer = optim.LBFGS([generated_image])

content_losses = []
style_losses = []

for step in range(1, STEPS + 1):
    current_step = step


    def closure():
        is_recorded = [False]
        optimizer.zero_grad()
        gen_feats = get_features(generated_image, vgg, CONTENT_LAYERS_IDX + STYLE_LAYERS_IDX)

        c_feat_g = gen_feats[CONTENT_LAYERS_IDX[0]]
        c_feat_c = content_feats[CONTENT_LAYERS_IDX[0]]
        c_loss = content_loss(c_feat_g, c_feat_c)

        s_loss = 0.0
        for idx in STYLE_LAYERS_IDX:
            g_feat = gen_feats[idx]
            g_gram = gram_matrix(g_feat)
            s_loss = s_loss + style_loss(g_gram, style_grams[idx])
        s_loss = s_loss / len(STYLE_LAYERS_IDX)
        style_losses.append(s_loss)
        content_losses.append(c_loss)
        tv_loss = torch.mean(torch.abs(generated_image[:, :, :, 1:] - generated_image[:, :, :, :-1])) + \
                  torch.mean(torch.abs(generated_image[:, :, 1:, :] - generated_image[:, :, :-1, :]))

        total_loss = CONTENT_WEIGHT * c_loss + STYLE_WEIGHT * s_loss + TV_WEIGHT * tv_loss

        if not is_recorded[0]:
            content_losses.append(c_loss.item())
            style_losses.append(s_loss.item())
            print(f"Step {current_step}/{STEPS} | "
                      f"Content Loss: {c_loss.item():.6f} | "
                      f"Style Loss: {s_loss.item():.6f} | "
                      f"Total Loss: {total_loss.item():.2f}")
            is_recorded = [1]

        total_loss.backward()

        return total_loss

    optimizer.step(closure)

out_im = tensor_to_image(generated_image.cpu())
out_im.save(OUTPUT_IMAGE_PATH)
