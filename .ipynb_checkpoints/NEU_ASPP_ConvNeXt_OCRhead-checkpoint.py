crop_size = (
    240,
    240,
)
data_root = 'data/NEU/'
dataset_type = 'NEUDataset'
default_hooks = dict(
    checkpoint=dict(
        by_epoch=False,
        interval=120,
        max_keep_ckpts=1,
        rule='greater',
        save_best=[
            'mIoU',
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
img_ratios = [
    0.8,
    0.9,
    1.0,
    1.1,
    1.2,
]
launcher = 'none'
load_from = None
log_level = 'INFO'
log_processor = dict(by_epoch=False)
data_preprocessor=dict(
    bgr_to_rgb=False,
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
    pad_val=0,
    seg_pad_val=255,
    size=crop_size,
    type='SegDataPreProcessor')
custom_imports = dict(
    imports=['mmpretrain.models'],
    allow_failed_imports=False)
checkpoint_file = 'https://download.openmmlab.com/mmclassification/v0/convnext/downstream/convnext-base_3rdparty_32xb128-noema_in1k_20220301-2a0ee547.pth'  # noqa
# 模型配置
model = dict(
    type='CascadeEncoderDecoder',  # 使用级联编解码器
    num_stages=2,
    data_preprocessor=data_preprocessor,
    pretrained=None,
    backbone=dict(
        type='mmpretrain.ConvNeXt',
        arch='base',
        out_indices=[0, 1, 2, 3],
        drop_path_rate=0.4,
        layer_scale_init_value=1.0,
        gap_before_final_norm=False,
        init_cfg=dict(
            type='Pretrained',
            checkpoint=checkpoint_file,
            prefix='backbone.')),
    decode_head=[
        dict(
            type='ASPPHead',
            in_channels=1024,
            channels=512,
            in_index=3,
            dilations=(1, 12, 24, 36),
            dropout_ratio=0.1,
            num_classes=4,
            norm_cfg=dict(type='BN', requires_grad=True),
            align_corners=False,
            loss_decode=dict(
                type='CrossEntropyLoss', 
                use_sigmoid=False, 
                loss_weight=0.4,
                class_weight=[0.1, 0.4, 0.4, 0.4])),
        dict(
            type='OCRHead',
            in_channels=1024,
            channels=512,
            in_index=3,
            ocr_channels=256,
            dropout_ratio=0.1,
            num_classes=4,
            norm_cfg=dict(type='BN', requires_grad=True),
            align_corners=False,
            loss_decode=[
                dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=False,
                    loss_weight=1.0,
                    class_weight=[0.1, 0.4, 0.4, 0.4]
                ),
                dict(
                    type='DiceLoss', 
                    loss_weight=0.3,  
                    eps=1e-5),
                dict(
                    type='FocalLoss',
                    use_sigmoid=True,
                    gamma=1.0,  # 降低 gamma 值
                    alpha=0.25,  # 调整 alpha 值
                    loss_weight=0.5,  # 降低权重
                    reduction='mean',
                    class_weight=[0.1, 0.4, 0.4, 0.4])
            ])
    ],
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=512,
        channels=256,
        num_classes=4,
        in_index=2,
        norm_cfg=dict(type='BN', requires_grad=True),
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', 
            use_sigmoid=False, 
            loss_weight=0.4,
            class_weight=[1.0, 3.0, 3.0, 3.0])),
    train_cfg=dict(
        num_classes=4,
        sync_bn=False,
        align_corners=False),
    test_cfg=dict(mode='whole'))
# 优化器配置
optim_wrapper = dict(
    type='AmpOptimWrapper',  # 使用混合精度训练
    optimizer=dict(
        type='AdamW', lr=2e-5, weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.05),
            'decode_head': dict(lr_mult=1.0),
            'auxiliary_head': dict(lr_mult=1.0)
        },
        decay_rate=0.9,
        decay_type='stage_wise',
        num_layers=12,
        ),
    clip_grad=dict(max_norm=10, norm_type=2),
    constructor='LearningRateDecayOptimizerConstructor',
    loss_scale='dynamic')
# 学习率调度器
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.001,
        by_epoch=False,
        begin=0,
        end=800),
    dict(
        type='CosineAnnealingLR',
        T_max=2300,
        by_epoch=False,
        begin=800,
        end=2300)
]
resume = False
test_cfg = dict(type='TestLoop')
test_pipeline = [
            dict(type='LoadImageFromFile'),
            dict(keep_ratio=True, 
                 scale=crop_size, 
                 type='Resize'),
            dict(reduce_zero_label=False, type='LoadAnnotations'),
            dict(type='PackSegInputs'),
        ]
test_dataloader = dict(
    batch_size=32,
    dataset=dict(
        data_prefix=dict(
            img_path='images/test', seg_map_path='annotations/test'),
        data_root=data_root,
        pipeline=test_pipeline,
        type='NEUDataset'),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
test_evaluator = dict(
    iou_metrics=[
        'mIoU',
        'mDice',
        'mFscore',
    ], type='IoUMetric')
train_cfg = dict(max_iters=2300, type='IterBasedTrainLoop', val_interval=120)
train_dataloader = dict(
    batch_size=64,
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
                scale=crop_size,
                type='RandomResize'),
            dict(cat_max_ratio=0.9, 
                 crop_size=crop_size, 
                 type='RandomCrop'),
            dict(keep_ratio=False, 
                 scale=crop_size, 
                 type='Resize'),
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
        type='NEUDataset'),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='InfiniteSampler'))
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
    batch_size=32,
    dataset=dict(
        data_prefix=dict(
            img_path='images/test', seg_map_path='annotations/test'),
        data_root=data_root,
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(keep_ratio=True, scale=crop_size, type='Resize'),
            dict(reduce_zero_label=False, type='LoadAnnotations'),
            dict(type='PackSegInputs'),
        ],
        type='NEUDataset'),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
val_evaluator = dict(
    iou_metrics=[
        'mIoU',
        'mDice',
        'mFscore',
    ], type='IoUMetric')
vis_backends = [
    dict(type='LocalVisBackend'),
]
# visualizer = dict(
#     name='visualizer',
#     type='SegLocalVisualizer',
#     vis_backends=[
#         dict(type='LocalVisBackend'),
#     ])
visualizer = dict(
    name='visualizer',
    type='SegLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend',  # ← 改这里
             save_dir='work_dirs/NEU_ASPP_ConvNeXt_OCRhead/tb_logs'  # 可选，指定日志目录
             )
    ])
work_dir = './work_dirs/NEU_ASPP_ConvNeXt_OCRhead'