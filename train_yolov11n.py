import torch
import os
import shutil
import random
import sys
import time
import argparse

# 尝试导入DirectML（可选）
try:
    import torch_directml
    DIRECTML_AVAILABLE = True
except ImportError:
    DIRECTML_AVAILABLE = False

try:
    from ultralytics import YOLO
except ImportError:
    print("错误: 未安装 ultralytics 库。请运行: pip install ultralytics")
    sys.exit(1)

def parse_args():
    parser = argparse.ArgumentParser(description='YOLOv11n CPU优化训练脚本')
    parser.add_argument('--data_dir', type=str, default=r'D:\Program Files\quick draw666\1.13 quickdraw\QuickDraw_sketches_final',
                        help='数据集目录路径')
    parser.add_argument('--max_per_class', type=int, default=300,
                        help='每个类别使用的最大图片数 (默认: 300)')
    parser.add_argument('--epochs', type=int, default=20,
                        help='训练轮数 (默认: 20)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批大小 (默认: 32)')
    parser.add_argument('--imgsz', type=int, default=224,
                        help='输入图像尺寸 (默认: 224)')
    parser.add_argument('--workers', type=int, default=4,
                        help='数据加载工作线程数 (默认: 4)')
    parser.add_argument('--force_cpu', action='store_true',
                        help='强制使用CPU，即使GPU可用')
    parser.add_argument('--augment', action='store_true', default=True,
                        help='启用数据增强 (默认: 启用)')
    parser.add_argument('--no_augment', action='store_false', dest='augment',
                        help='禁用数据增强')
    parser.add_argument('--cache', action='store_true', default=False,
                        help='启用数据缓存以加速训练')
    parser.add_argument('--save_dir', type=str, default='yolov11n_classification',
                        help='训练结果保存目录 (默认: yolov11n_classification)')
    parser.add_argument('--model_name', type=str, default='yolov11n-cls.pt',
                        help='预训练模型文件名 (默认: yolov11n-cls.pt)')
    parser.add_argument('--output_name', type=str, default='yolov11n_cls_cpu_optimized.pt',
                        help='微调后模型输出文件名 (默认: yolov11n_cls_cpu_optimized.pt)')
    parser.add_argument('--cleanup', action='store_true', default=True,
                        help='训练后清理临时数据集 (默认: 启用)')
    return parser.parse_args()

def main():
    global DIRECTML_AVAILABLE
    args = parse_args()

    # 设备检测
    device = 'cpu'
    device_name = 'CPU'

    if not args.force_cpu:
        if DIRECTML_AVAILABLE:
            try:
                dml_device = torch_directml.device()
                # 测试DirectML设备
                x = torch.randn(10, 10).to(dml_device)
                y = torch.randn(10, 10).to(dml_device)
                z = torch.matmul(x, y)
                device = dml_device
                device_name = 'DirectML (GPU加速)'
                print(f"[OK] DirectML可用，使用GPU加速")
            except Exception as e:
                print(f"[WARN] DirectML检测失败: {e}")
                DIRECTML_AVAILABLE = False

        if device == 'cpu' and torch.cuda.is_available():
            device = 'cuda'
            device_name = 'CUDA (NVIDIA GPU)'
            print(f"[OK] CUDA可用，使用GPU加速")

    print(f"使用设备: {device_name}")
    if device_name == 'CPU':
        print("CPU训练模式 - 已针对CPU进行优化")
    else:
        print("GPU加速已启用")

    # 根据设备动态调整参数（如果用户未指定）
    if device_name == 'CPU' and not any([args.max_per_class != 300, args.epochs != 20, args.batch_size != 32]):
        # CPU优化参数
        args.max_per_class = 300   # CPU内存允许，可适当增加
        args.epochs = 20           # 更多轮次以获得更好精度
        args.batch_size = 32       # 根据CPU内存调整
        args.workers = 4           # 多线程数据加载
        print(f"使用CPU优化参数: max_per_class={args.max_per_class}, epochs={args.epochs}, "
              f"batch_size={args.batch_size}, workers={args.workers}")

    # 获取类别列表
    if not os.path.exists(args.data_dir):
        print(f"错误: 数据集目录不存在: {args.data_dir}")
        sys.exit(1)

    categories = [d for d in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, d))]
    categories.sort()
    print(f"发现类别: {len(categories)}类")
    if len(categories) <= 20:
        print(f"类别列表: {categories}")
    else:
        print(f"前10个类别: {categories[:10]}...")

    # 创建临时数据集目录（YOLOv11要求train/val子目录结构）
    temp_data_dir = 'temp_dataset_cpu_optimized'
    if os.path.exists(temp_data_dir):
        shutil.rmtree(temp_data_dir)

    train_dir = os.path.join(temp_data_dir, 'train')
    val_dir = os.path.join(temp_data_dir, 'val')
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    print(f"\n创建临时数据集 (每个类别最多{args.max_per_class}张图片, 80%训练, 20%验证)...")
    start_time = time.time()

    total_images = 0
    train_count = 0
    val_count = 0

    # 过滤掉空类别
    valid_categories = []
    for cls in categories:
        cls_dir = os.path.join(args.data_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        images = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if len(images) == 0:
            print(f"  跳过空类别: {cls}")
            continue
        valid_categories.append(cls)

    categories = valid_categories
    print(f"有效类别数: {len(categories)}")

    for cls in categories:
        cls_dir = os.path.join(args.data_dir, cls)
        images = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        if len(images) > args.max_per_class:
            selected = random.sample(images, args.max_per_class)
        else:
            selected = images

        # 随机打乱
        random.shuffle(selected)
        split_idx = int(0.8 * len(selected))
        train_images = selected[:split_idx]
        val_images = selected[split_idx:]

        # 创建类别子目录
        cls_train_dir = os.path.join(train_dir, cls)
        cls_val_dir = os.path.join(val_dir, cls)
        os.makedirs(cls_train_dir, exist_ok=True)
        os.makedirs(cls_val_dir, exist_ok=True)

        # 复制训练图片
        for img in train_images:
            src = os.path.join(cls_dir, img)
            dst = os.path.join(cls_train_dir, img)
            shutil.copy2(src, dst)

        # 复制验证图片
        for img in val_images:
            src = os.path.join(cls_dir, img)
            dst = os.path.join(cls_val_dir, img)
            shutil.copy2(src, dst)

        total_images += len(selected)
        train_count += len(train_images)
        val_count += len(val_images)

        if len(categories) <= 30 or cls in categories[:5] or cls in categories[-5:]:
            print(f"  {cls}: 总共{len(selected)}张 (训练:{len(train_images)}, 验证:{len(val_images)})")

    dataset_time = time.time() - start_time
    print(f"临时数据集创建完成! 总图片数: {total_images}, 训练集: {train_count}, 验证集: {val_count}, 耗时: {dataset_time:.1f}秒")

    # 加载YOLOv11n分类模型（尝试多个可能的名字）
    model_candidates = [
        args.model_name,  # 用户指定的模型
        'yolov11n-cls.pt',  # YOLOv11分类模型
        'yolo11n.pt',       # 现有的YOLOv11检测模型
        'yolov8n-cls.pt',   # 回退到YOLOv8分类模型
    ]

    model = None
    model_path = None

    for model_candidate in model_candidates:
        print(f"尝试加载模型: {model_candidate}")
        if os.path.exists(model_candidate):
            print(f"  找到本地文件")
        else:
            print(f"  本地未找到，尝试下载...")

        try:
            model = YOLO(model_candidate)
            model_path = model_candidate
            print(f"✅ 成功加载模型: {model_candidate}")
            break
        except Exception as e:
            print(f"❌ 加载失败: {e}")

    if model is None:
        print("错误: 无法加载任何YOLO模型")
        print("请确保已安装ultralytics库，并且有以下模型之一:")
        print("1. yolov11n-cls.pt (YOLOv11分类模型)")
        print("2. yolo11n.pt (YOLOv11检测模型)")
        print("3. yolov8n-cls.pt (YOLOv8分类模型)")
        print("或者手动下载模型并放置在当前目录")
        sys.exit(1)

    # 将模型移动到设备（如果可能）
    if device != 'cpu':
        try:
            model.model.to(device)
            print(f"已将模型移动到设备: {device}")
        except Exception as e:
            print(f"模型移动失败，继续使用CPU: {e}")
            device = 'cpu'
            device_name = 'CPU'

    # 训练模型
    print(f"\n开始训练...")
    print(f"训练参数:")
    print(f"  - 总图片数: {total_images}")
    print(f"  - 类别数: {len(categories)}")
    print(f"  - epochs: {args.epochs}")
    print(f"  - batch_size: {args.batch_size}")
    print(f"  - workers: {args.workers}")
    print(f"  - imgsz: {args.imgsz}")
    print(f"  - 数据增强: {'启用' if args.augment else '禁用'}")
    print(f"  - 设备: {device_name}")

    # 设备字符串转换
    if device_name == 'DirectML (GPU加速)':
        device_str = 'cpu'  # DirectML使用'cpu'字符串
    elif device_name == 'CUDA (NVIDIA GPU)':
        device_str = 'cuda'
    else:
        device_str = 'cpu'

    start_train = time.time()
    results = model.train(
        data=temp_data_dir,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch_size,
        device=device_str,
        amp=True,  # CPU训练禁用混合精度
        pretrained=True,
        seed=42,
        workers=args.workers,
        project=args.save_dir,
        name='quickdraw_cpu_optimized',
        exist_ok=True,
        task='classify',
        augment=args.augment,
        cache=args.cache,
        verbose=True,
        patience=20,  # 早停耐心值
        save=True,
        save_period=1,
        cos_lr=True,  # 余弦学习率调度
        label_smoothing=0.1,
        dropout=0.1,
        profile=True
    )

    train_time = time.time() - start_train

    # 保存训练好的模型
    model.save(args.output_name)
    print(f"\n✅ 训练完成! 模型已保存为 {args.output_name}")

    # 清理临时数据集
    if args.cleanup:
        if os.path.exists(temp_data_dir):
            shutil.rmtree(temp_data_dir)
            print("临时数据集已清理")

    # 训练总结
    print("\n" + "="*60)
    print("训练总结:")
    print(f"- 总类别数: {len(categories)}")
    print(f"- 总图片数: {total_images}")
    print(f"- 每个类别最大图片数: {args.max_per_class}")
    print(f"- 训练轮数: {args.epochs}")
    print(f"- 使用设备: {device_name}")
    print(f"- 数据集创建时间: {dataset_time:.1f}秒")
    print(f"- 训练时间: {train_time:.1f}秒 ({train_time/60:.1f}分钟)")
    print(f"- 总时间: {dataset_time + train_time:.1f}秒 ({ (dataset_time + train_time)/60:.1f}分钟)")
    print(f"- 平均每个epoch时间: {train_time/args.epochs:.1f}秒")
    print("="*60)

    # 快速验证
    print("\n快速验证训练效果...")
    try:
        val_cls = random.choice(categories)
        val_dir = os.path.join(args.data_dir, val_cls)
        val_images = [f for f in os.listdir(val_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        if val_images:
            test_img = os.path.join(val_dir, random.choice(val_images))
            results = model.predict(test_img, imgsz=args.imgsz, device=device_str, verbose=False)
            pred_cls = results[0].probs.top1
            print(f"测试图片 ({val_cls}) -> 模型预测: {pred_cls}")
            if val_cls == pred_cls:
                print(f"✅ 预测正确!")
            else:
                print(f"⚠️ 预测错误，可能需更多训练")
    except Exception as e:
        print(f"验证测试跳过: {e}")

    print("\n🎯 训练完成！下一步:")
    print(f"1. 使用微调后的模型启动服务: python app_finetuned.py")
    print(f"2. 修改app_finetuned.py中模型路径为: '{args.output_name}'")
    print(f"3. 访问: http://localhost:5000")
    print(f"4. 如需更好效果，可增加epochs或数据量重新训练")

if __name__ == '__main__':
    main()