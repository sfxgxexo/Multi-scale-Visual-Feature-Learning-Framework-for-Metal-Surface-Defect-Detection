norm_cfg = dict(type='BN', requires_grad=True)
custom_imports = dict(imports='mmpretrain.models', allow_failed_imports=False)
checkpoint_file = 'https://download.openmmlab.com/mmclassification/v0/convnext-v2/convnext-v2-large_fcmae-in21k-pre_3rdparty_in1k_20230104-d9c4dc0c.pth'  # noqa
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
    pretrained=None, # 通常保持None，因为init_cfg会处理预训练
    backbone=dict(
        type='mmpretrain.ConvNeXt', # 保持这个类型，表示从mmpretrain导入
        arch='large', # ConvNeXt V2 的架构，这里依然是 'large'
        out_indices=[0, 1, 2, 3],
        drop_path_rate=0.4, # 保持与你原配置一致
        layer_scale_init_value=0.0, # <--- ConvNeXt V2 的关键参数，从mmpretrain配置中提取
        use_grn=True, # <--- ConvNeXt V2 的关键参数，从mmpretrain配置中提取
        gap_before_final_norm=False,
        init_cfg=dict(
            type='Pretrained',
            # <--- 请将这里替换为 ConvNeXt V2 large 在 ImageNet 上的预训练权重 URL
            # 例如：'https://download.openmmlab.com/mmpretrain/v1.0/convnext_v2/convnext-v2-large_fcmae-pre_3rdparty_in1k_20230103-91e813f8.pth'
            checkpoint=checkpoint_file,
            prefix='backbone.') # 确保前缀正确，加载到backbone部分
    ),
    decode_head=dict(
        type='UPerHeadDAPPM',  # 类名已改为 UPerHeadDAPPM
        in_channels=[192, 384, 768, 1536],
        in_index=[0, 1, 2, 3],
        pool_scales=(1, 2, 3, 6),  # 这个参数可以保留，它不会影响 DAPPM 模块本身的行为，因为 DAPPM 有自己的核尺寸和步长配置。
        channels=512,
        dropout_ratio=0.1,
        num_classes=4,
        norm_cfg=norm_cfg,
        # === 新增或明确的配置开始 ===
        act_cfg=dict(type='ReLU', inplace=True),  # 明确指定激活函数配置
        conv_cfg=dict(type='Conv2d'),
        # === 新增或明确的配置结束 ===
        align_corners=False,
        loss_decode=[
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
        ]),
    auxiliary_head=dict(
        type='FCNHead', # 辅助头保持不变
        in_channels=768,
        in_index=2,
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=4,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4)),
    # model training and testing settings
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
             save_dir='/gz-data/work_dirs/NEU_ConvNeXt2_dappm_uperhead/tb_logss'  # 可选，指定日志目录
             )
    ])

work_dir = '/gz-data/work_dirs/NEU_ConvNeXt2_dappm_uperhead'