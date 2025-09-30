import torch
from collections import defaultdict
from wan.modules.s2v.model_s2v import WanModel_S2V


def inspect_model(checkpoint_dir, device="cuda", dtype=torch.float16):
    # ==== 2. 定义并加载 transformer ====
    noise_model = WanModel_S2V.from_pretrained(
        checkpoint_dir,
        torch_dtype=dtype,
        device_map=device
    )

    print("=" * 80)
    print("✅ Noise Model (WanModel_S2V) Loaded from:", checkpoint_dir)
    print("=" * 80)

    # ==== 3. 打印整体结构 ====
    print("\n📌 Model Structure:")
    print(noise_model)

    # ==== 4. 打印参数详情 ====
    total_params = sum(p.numel() for p in noise_model.parameters())
    trainable_params = sum(p.numel() for p in noise_model.parameters() if p.requires_grad)

    print("\n📌 Parameter Statistics:")
    print(f"  Total parameters     : {total_params:,}")
    print(f"  Trainable parameters : {trainable_params:,}")

    # 按模块统计参数量
    param_count = defaultdict(int)
    for name, param in noise_model.named_parameters():
        module = name.split(".")[0]  # 取第一层模块名
        param_count[module] += param.numel()

    print("\n📌 Parameters by Module:")
    for module, count in param_count.items():
        print(f"  {module:20s} : {count:,}")

    # ==== 5. 保存结构到文件 ====
    with open("noise_model_structure.txt", "w", encoding="utf-8") as f:
        f.write(str(noise_model))

    print("\n✅ Model structure saved to noise_model_structure.txt")

    return noise_model


if __name__ == "__main__":
    # TODO: 修改成你自己的 checkpoint 路径
    checkpoint_dir = "/mnt/cfs/shanhai/zhouyang/Wan2.2-S2V-14B"
    noise_model = inspect_model(checkpoint_dir)
