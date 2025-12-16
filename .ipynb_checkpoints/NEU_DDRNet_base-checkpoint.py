norm_cfg = dict(type='BN', requires_grad=True)  # 归一化层，使用BatchNorm，且可训练

crop_size = (240, 240)  # 裁剪尺寸

data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],  # RGB均值（ImageNet标准）
    std=[58.395, 57.12, 57.375],     # RGB标准差
    bgr_to_rgb=True,                 # 输入图片通道顺序从BGR转为RGB
    pad_val=0,                      # 输入padding填充值
    seg_pad_val=255,                # 分割mask的padding填充值，255一般是忽略标签
    size=crop_size                  # 预处理时resize和裁剪大小
)

# 预训练权重，使用DDRNet23官方的ImageNet预训练权重
checkpoint = 'https://download.openmmlab.com/mmsegmentation/v0.5/ddrnet/ddrnet23-in1k-pretrained_20210228-82a24b84.pth'

model = dict(
    type='EncoderDecoder',       # 编码器-解码器结构的语义分割模型
    data_preprocessor=data_preprocessor,
    pretrained=None,             # 这里不使用model的pretrained字段，init_cfg会加载权重
    backbone=dict(
        type='DDRNet23',         # DDRNet23主干网络，原论文设计
        in_channels=3,           # 输入通道为3（RGB图像）
        channels=64,             # 主干网络基本通道数
        ppm_channels=128,        # PPM模块通道数（多尺度池化模块）
        norm_cfg=norm_cfg,       # 归一化配置
        align_corners=False,     # 插值时是否对齐corners
        init_cfg=dict(type='Pretrained', checkpoint=checkpoint),  # 加载预训练权重
    ),
    decode_head=dict(
        type='DDRHead',           # DDRNet的解码头结构
        in_channels=64 * 4,      # 输入通道数是64的4倍，因多个分支concat
        channels=64,             # 解码头内部通道数
        dropout_ratio=0.1,       # dropout比例
        num_classes=4,           # 分类数目，4类
        norm_cfg=norm_cfg,       # 归一化配置
        align_corners=False,     # 插值对齐corners参数
        loss_decode=dict(
            type='CrossEntropyLoss',  # 损失函数使用交叉熵
            use_sigmoid=False,        # 是否使用sigmoid（分类任务不用）
            loss_weight=1.0,          # 损失权重
            class_weight=[0.39, 0.70, 0.60, 0.61]  # 每类权重
        )
    ),
    train_cfg=dict(),             # 训练配置，默认空
    test_cfg=dict(mode='whole')  # 测试模式为whole，整体推理
)

# 训练、验证、测试数据加载器、优化器等保持不变，直接用你原先的配置即可
