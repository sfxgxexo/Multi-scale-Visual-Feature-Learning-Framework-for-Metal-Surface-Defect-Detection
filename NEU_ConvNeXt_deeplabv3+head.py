norm_cfg = dict(type='BN', requires_grad=True)
custom_imports = dict(imports='mmpretrain.models', allow_failed_imports=False)
checkpoint_file = 'https://download.openmmlab.com/mmclassification/v0/convnext/downstream/convnext-large_3rdparty_in21k_20220301-e6e0ea0a.pth'  # noqa
crop_size = (
    240,
    240,
)
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[
            0.485,
            0.456,
            0.406,
        ],
        std=[
            0.229,
            0.224,
            0.225,
        ],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=crop_size)
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    pretrained=None, # 保留 None，因为 ConvNeXt 的预训练权重通过 init_cfg 处理
    backbone=dict(
        type='mmpretrain.ConvNeXt',
        arch='large',
        out_indices=[0, 1, 2, 3],
        drop_path_rate=0.4,
        layer_scale_init_value=1.0,
        gap_before_final_norm=False,
        init_cfg=dict(
            type='Pretrained', checkpoint=checkpoint_file,
            prefix='backbone.')),
    decode_head=dict(
        type='DepthwiseSeparableASPPHead', # 解码器类型改为 DeepLabV3+ 风格
        in_channels=1536, # ConvNeXt-Large 最后一阶段的输出通道数
        in_index=3, # 使用 ConvNeXt 的第四个（索引为 3）特征图
        channels=512, # 解码器内部通道数 (可调整)
        dilations=(1, 12, 24, 36), # 标准的 ASPP 空洞卷积膨胀率
        c1_in_channels=192,# ConvNeXt-Large 倒数第二个（索引为 1）阶段的输出通道数，用于低层特征融合
        c1_channels=48, # 低层特征分支的通道数 (可调整)
        dropout_ratio=0.1,
        num_classes=4,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=[ # 保留你原有的损失函数
            dict(loss_name='loss_dice',
                 loss_weight=0.4,
                 type='DiceLoss'),
            dict(
                alpha=[0.1, 0.3, 0.2, 0.2],
                gamma=2.0,
                loss_name='loss_focal',
                loss_weight=0.4,
                type='FocalLoss',
                use_sigmoid=True,
                class_weight=[0.39, 0.63, 0.60, 0.61]),
            # dict(
            #     type='CrossEntropyLoss',
            #     loss_name='loss_ce',
            #     loss_weight=1.0,
            #     use_sigmoid=False,
            #     class_weight=[0.78, 2.48, 2.5, 2.26, 2.24]
            #     )
        ]),
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=768, # ConvNeXt-Large 第三阶段的输出通道数
        in_index=2, # 辅助头使用第三个（索引为 2）特征图
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=4,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4)),
    # 模型训练和测试设置
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

data_root = 'data/NEU/'
dataset_type = 'NEUDataset'
default_hooks = dict(
    checkpoint=dict(
        by_epoch=False,
        interval=454,
        max_keep_ckpts=1,
        rule='greater',
        save_best=[
            'mPrecision',
        ],
        type='CheckpointHook'),
    logger=dict(interval=50, log_metric_by_epoch=False, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='SegVisualizationHook'))

default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))

launcher = 'none'
load_from = None
log_level = 'INFO'
log_processor = dict(by_epoch=False)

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

param_scheduler = [
    dict(
        type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=454),
    dict(
        type='CosineAnnealingLR',
        T_max=13613,
        by_epoch=False,
        begin=454,
        end=13613)
]


resume = False
test_cfg = dict(type='TestLoop')
test_pipeline = [
            dict(type='LoadImageFromFile'),
            dict(keep_ratio=True, scale=(
                240,
                240,
            ), type='Resize'),
            dict(reduce_zero_label=False, type='LoadAnnotations'),
            dict(type='PackSegInputs'),
        ]
test_dataloader = dict(
    batch_size=8,
    dataset=dict(
        data_prefix=dict(
            img_path='images/test', seg_map_path='annotations/test'),
        data_root=data_root,
        pipeline=test_pipeline,
        type=dataset_type),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
test_evaluator = dict(
    iou_metrics=[
        'mIoU',
        'mDice',
        'mFscore',
    ],
    nan_to_num=0.0,
    type='IoUMetric')
train_cfg = dict(max_iters=13613, type='IterBasedTrainLoop', val_interval=454)
#**
train_dataloader = dict(
    batch_size=8,
    dataset=dict(
        data_prefix=dict(
            img_path='images/train', seg_map_path='annotations/train'),
        data_root=data_root,
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(reduce_zero_label=False, type='LoadAnnotations'),
            dict(
                keep_ratio=True,
                ratio_range=(
                    0.8,
                    1.2,
                ),
                scale=(
                    240,
                    240,
                ),
                type='RandomResize'),
            dict(cat_max_ratio=0.9, crop_size=(
                240,
                240,
            ), type='RandomCrop'),
            dict(keep_ratio=False, scale=(
                240,
                240,
            ), type='Resize'),
            dict(prob=0.5, type='RandomFlip'),
            dict(
                brightness_delta=10,
                contrast_range=(
                    0.9,
                    1.1,
                ),
                hue_delta=5,
                saturation_range=(
                    0.9,
                    1.1,
                ),
                type='PhotoMetricDistortion'),
            dict(type='PackSegInputs'),
        ],
        type=dataset_type),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='InfiniteSampler'))
## **

tta_pipeline = [
    dict(backend_args=None, type='LoadImageFromFile'),
    dict(
        transforms=[
            [
                dict(keep_ratio=True, scale_factor=0.8, type='Resize'),
                dict(keep_ratio=True, scale_factor=0.9, type='Resize'),
                dict(keep_ratio=True, scale_factor=1.0, type='Resize'),
                dict(keep_ratio=True, scale_factor=1.1, type='Resize'),
                dict(keep_ratio=True, scale_factor=1.2, type='Resize'),
            ],
            [
                dict(direction='horizontal', prob=0.0, type='RandomFlip'),
                dict(direction='horizontal', prob=1.0, type='RandomFlip'),
            ],
            [
                dict(type='LoadAnnotations'),
            ],
            [
                dict(type='PackSegInputs'),
            ],
        ],
        type='TestTimeAug'),
]
val_cfg = dict(type='ValLoop')
val_dataloader = dict(
    batch_size=8,
    dataset=dict(
        data_prefix=dict(
            img_path='images/test', seg_map_path='annotations/test'),
        data_root=data_root,
        pipeline=test_pipeline,
        type=dataset_type),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
val_evaluator = test_evaluator

vis_backends = [
    dict(type='LocalVisBackend'),
]
# visualizer = dict(
#     name='visualizer',
#     type='SegLocalVisualizer',
#     vis_backends=[
#         dict(type='LocalVisBackend'),
#         dict(type='WandbVisBackend',  # 上传 WandB
#              init_kwargs=dict(
#                  project='defect_segmentation_project',  # 你 WandB 上的项目名，可以自定义
#                  name='ConvNeXt_run1' , # 这次 run 的名字，也可以动态赋值
#                  # mode='offline',  # 'online' for real-time updates, 'offline' for batch logging
#
#              ))
#
#     ])
visualizer = dict(
    name='visualizer',
    type='SegLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend',  # ← 改这里
             save_dir='work_dirs/NEU_ConvNeXt/tb_logs'  # 可选，指定日志目录
             )
    ])

work_dir = './work_dirs/NEU_ConvNeXt'