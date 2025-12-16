norm_cfg = dict(type='BN', requires_grad=True)
crop_size = (
    240,
    240,
)
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=crop_size)
checkpoint = 'https://download.openmmlab.com/mmsegmentation/v0.5/ddrnet/pretrain/ddrnet23-in1kpre_3rdparty-9ca29f62.pth'
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    pretrained=None,
    backbone=dict(
        init_cfg=dict(
            type='Pretrained', checkpoint=checkpoint),
        type='DDRNet',
        in_channels=3,
        channels=64,
        ppm_channels=128,
        align_corners=False,
        norm_cfg=norm_cfg),
    decode_head=dict(
        type='DDRHead',
        in_channels=64 * 4,
        channels=64,
        dropout_ratio=0.1,
        num_classes=4,
        align_corners=False,
        norm_cfg=norm_cfg,
        loss_decode=[
            dict(
                type='OhemCrossEntropy',
                thres=0.9,
                min_kept=131072,
                loss_weight=1.0,
                class_weight=[0.39, 0.70, 0.60, 0.61]),
            dict(
                type='OhemCrossEntropy',
                thres=0.9,
                min_kept=131072,
                class_weight=[0.39, 0.70, 0.60, 0.61],
                loss_weight=0.4),
        ]),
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
    visualization=dict(type='SegVisualizationHook',draw=True,interval=50))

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
    optimizer=dict(type='AdamW', lr=0.00006, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2))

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
#     ])
visualizer = dict(
    type='SegLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),  # 本地保存
        dict(type='WandbVisBackend',   # 上传 WandB
             init_kwargs=dict(
                 project='defect_segmentation_project',  # 你 WandB 上的项目名，可以自定义
                 name='DDRnet_run1'  # 这次 run 的名字，也可以动态赋值
             ))
    ],
    name='visualizer')
work_dir = './work_dirs/NEU_DDRNet' 