# PIDNet 的预训练模型检查点，已更新为 PIDNet-M
checkpoint_file = 'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/pidnet/pidnet-m_imagenet1k_20230306-39893c52.pth'  # noqa

# 裁剪尺寸，与 ConvNeXt 配置保持一致
crop_size = (240, 240)

# 数据预处理器配置，与 ConvNeXt 配置保持一致
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[0.485 * 255, 0.456 * 255, 0.406 * 255], # 转换到 0-255 范围
    std=[0.229 * 255, 0.224 * 255, 0.225 * 255], # 转换到 0-255 范围
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=crop_size)

# 归一化层配置
norm_cfg = dict(type='SyncBN', requires_grad=True)

# 模型配置
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    backbone=dict(
        type='PIDNet',
        in_channels=3,
        channels=64, # 已从 32 修改为 64 (PIDNet-M)
        ppm_channels=96,
        num_stem_blocks=2,
        num_branch_blocks=3,
        align_corners=False,
        norm_cfg=norm_cfg,
        act_cfg=dict(type='ReLU', inplace=True),
        init_cfg=dict(type='Pretrained', checkpoint=checkpoint_file)), # 引用新的 checkpoint_file
    decode_head=dict(
        type='PIDHead',
        in_channels=256, # 已从 128 修改为 256 (PIDNet-M)
        channels=128,
        num_classes=4, # 类别数量改为 4
        norm_cfg=norm_cfg,
        act_cfg=dict(type='ReLU', inplace=True),
        align_corners=True,
        loss_decode=[
            dict(
                type='CrossEntropyLoss',
                use_sigmoid=False,
                class_weight=[0.39, 0.63, 0.60, 0.61], # 为 4 类添加 class_weight
                loss_weight=0.4),
            dict(
                type='OhemCrossEntropy',
                thres=0.9,
                min_kept=131072,
                class_weight=[0.39, 0.63, 0.60, 0.61], # 为 4 类添加 class_weight
                loss_weight=1.0),
            dict(type='BoundaryLoss', loss_weight=20.0),
            dict(
                type='OhemCrossEntropy',
                thres=0.9,
                min_kept=131072,
                class_weight=[0.39, 0.63, 0.60, 0.61], # 为 4 类添加 class_weight
                loss_weight=1.0)
        ]),
    # auxiliary_head=dict(
    #     type='FCNHead',
    #     in_channels=768,
    #     in_index=2,
    #     channels=256,
    #     num_convs=1,
    #     concat_input=False,
    #     dropout_ratio=0.1,
    #     num_classes=4, # 类别数量改为 4
    #     norm_cfg=norm_cfg,
    #     align_corners=False,
    #     loss_decode=dict(
    #         type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4)),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

# 数据集类型和根目录
data_root = 'data/NEU/'
dataset_type = 'NEUDataset'

# 训练管道，参照 ConvNeXt 并为 NEU 数据集调整
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(reduce_zero_label=False, type='LoadAnnotations'), # 为 NEU 数据集添加 grayscale
    dict(
        keep_ratio=True,
        ratio_range=(0.8, 1.2,),
        scale=crop_size,
        type='RandomResize'),
    dict(cat_max_ratio=0.9, crop_size=crop_size, type='RandomCrop'),
    dict(keep_ratio=False, scale=crop_size, type='Resize'),
    dict(prob=0.5, type='RandomFlip'),
    dict(
        brightness_delta=10,
        contrast_range=(0.9, 1.1,),
        hue_delta=5,
        saturation_range=(0.9, 1.1,),
        type='PhotoMetricDistortion'),
    dict(type='GenerateEdge', edge_width=4),  # <-- 新增生成边缘标签
    dict(type='PackSegInputs')
]

# 训练数据加载器
train_dataloader = dict(
    batch_size=8, # 与 ConvNeXt 保持一致
    dataset=dict(
        data_prefix=dict(
            img_path='images/train', seg_map_path='annotations/train'),
        data_root=data_root,
        pipeline=train_pipeline,
        type=dataset_type),
    num_workers=8, # 与 ConvNeXt 保持一致
    persistent_workers=True,
    sampler=dict(shuffle=True, type='InfiniteSampler'))

# 迭代次数，与 ConvNeXt 保持一致
iters = 13613

# 优化器配置，参照 ConvNeXt
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.00005, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.05),
            'decode_head': dict(lr_mult=1.0),
            'auxiliary_head': dict(lr_mult=1.0)
        }))

# 学习率调度，参照 ConvNeXt
param_scheduler = [
    dict(
        type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=454),
    dict(
        type='CosineAnnealingLR',
        T_max=iters,
        by_epoch=False,
        begin=454,
        end=iters)
]

# 训练配置
train_cfg = dict(
    type='IterBasedTrainLoop', max_iters=iters, val_interval=454) # val_interval 与 ConvNeXt 保持一致

# 默认钩子配置，参照 ConvNeXt
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=454, # 与 ConvNeXt 保持一致
        save_best='mPrecision', # 与 ConvNeXt 保持一致
        max_keep_ckpts=1, # 与 ConvNeXt 保持一致
        rule='greater'), # 与 ConvNeXt 保持一致
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))

# 随机种子
randomness = dict(seed=304)

# 测试管道，参照 ConvNeXt 并为 NEU 数据集调整
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(keep_ratio=True, scale=crop_size, type='Resize'), # 使用新的 crop_size
    dict(reduce_zero_label=False, type='LoadAnnotations'), # 为 NEU 数据集添加 grayscale
    dict(type='PackSegInputs'),
]

# 测试数据加载器
test_dataloader = dict(
    batch_size=8, # 与 ConvNeXt 保持一致
    dataset=dict(
        data_prefix=dict(
            img_path='images/test', seg_map_path='annotations/test'),
        data_root=data_root,
        pipeline=test_pipeline,
        type=dataset_type),
    num_workers=8, # 与 ConvNeXt 保持一致
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))

# 测试评估器
test_evaluator = dict(
    iou_metrics=[
        'mIoU',
        'mDice',
        'mFscore',
    ],
    nan_to_num=0.0,
    type='IoUMetric')

# 验证配置和数据加载器，与测试配置一致
val_cfg = dict(type='ValLoop')
val_dataloader = dict(
    batch_size=8, # 与 ConvNeXt 保持一致
    dataset=dict(
        data_prefix=dict(
            img_path='images/test', seg_map_path='annotations/test'),
        data_root=data_root,
        pipeline=test_pipeline,
        type=dataset_type),
    num_workers=8, # 与 ConvNeXt 保持一致
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
val_evaluator = test_evaluator

# === 完整的 runtime 配置 ===
default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))

launcher = 'none'
load_from = None
log_level = 'INFO'
log_processor = dict(by_epoch=False)

resume = False
test_cfg = dict(type='TestLoop')
val_cfg = dict(type='ValLoop')

# 可视化后端
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(type='TensorboardVisBackend',
         save_dir='/gz-data/work_dirs/NEU_pidnet/tb_logs'),

]
visualizer = dict(
    name='visualizer',
    type='SegLocalVisualizer',
    vis_backends=vis_backends)

# TTA 模型配置
# tta_model = dict(type='SegTTAModel')

# 工作目录
work_dir = '/gz-data/work_dirs/NEU_pidnet' # 工作目录保持一致，但模型已升级为 M 版本