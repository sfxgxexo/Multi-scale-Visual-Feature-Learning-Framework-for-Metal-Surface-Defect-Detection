# _base_ = [
#     '../_base_/models/san_vit-b16.py', '../_base_/datasets/coco-stuff164k.py',
#     '../_base_/default_runtime.py', '../_base_/schedules/schedule_160k.py'
# ]
# model settings
norm_cfg = dict(type='SyncBN', requires_grad=True)

# 根据 NEU_ConvNeXt2_dappm_uperhead.py 修改数据预处理器
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[0.485 * 255, 0.456 * 255, 0.406 * 255], # 转换到 0-255 范围
    std=[0.229 * 255, 0.224 * 255, 0.225 * 255], # 转换到 0-255 范围
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size_divisor=240, # 调整为 crop_size 的倍数
    test_cfg=dict(size_divisor=32))

# 根据 NEU_ConvNeXt2_dappm_uperhead.py 修改 num_classes
num_classes = 4
model = dict(
    type='MultimodalEncoderDecoder', # 确保这里有 type
    data_preprocessor=data_preprocessor,
    pretrained='https://download.openmmlab.com/mmsegmentation/v0.5/san/clip_vit-base-patch16-224_3rdparty-d08f8887.pth', # 使用外部的 pretrained 链接
    asymetric_input=True,
    encoder_resolution=0.5,
    image_encoder=dict(
        type='VisionTransformer',
        img_size=(224, 224),
        patch_size=16,
        patch_pad=0,
        in_channels=3,
        embed_dims=768,
        num_layers=9,
        num_heads=12,
        mlp_ratio=4,
        out_origin=True,
        out_indices=(2, 5, 8),
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        with_cls_token=True,
        output_cls_token=True,
        patch_bias=False,
        pre_norm=True,
        norm_cfg=dict(type='LN', eps=1e-5),
        act_cfg=dict(type='GELU'),
        norm_eval=False,
        interpolate_mode='bicubic',
        frozen_exclude=['pos_embed']),
    text_encoder=dict(
        type='CLIPTextEncoder',
        dataset_name='NEUDataset', # 修改为您的数据集名称
        templates='vild',
        embed_dims=512,
        num_layers=12,
        num_heads=8,
        mlp_ratio=4,
        output_dims=512,
        cache_feature=True,
        cat_bg=True,
        norm_cfg=dict(type='LN', eps=1e-5)
        ),
    decode_head=dict(
        type='SideAdapterCLIPHead',
        num_classes=num_classes,
        deep_supervision_idxs=[7],
        san_cfg=dict(
            in_channels=3,
            clip_channels=768,
            embed_dims=240,
            patch_size=16,
            patch_bias=True,
            num_queries=100,
            cfg_encoder=dict(
                num_encode_layer=8,
                num_heads=6,
                mlp_ratio=4
            ),
            fusion_index=[0, 1, 2, 3],
            cfg_decoder=dict(
                num_heads=12,
                num_layers=1,
                embed_channels=256,
                mlp_channels=256,
                num_mlp=3,
                rescale=True),
            norm_cfg=dict(type='LN', eps=1e-6),
        ),
        maskgen_cfg=dict(
            sos_token_format='cls_token',
            sos_token_num=100,
            cross_attn=False,
            num_layers=3,
            embed_dims=768,
            num_heads=12,
            mlp_ratio=4,
            qkv_bias=True,
            out_dims=512,
            final_norm=True,
            act_cfg=dict(type='GELU'),
            norm_cfg=dict(type='LN', eps=1e-5),
            frozen_exclude=[]
        ),
        align_corners=False,
        train_cfg=dict(
            num_points=12544,
            oversample_ratio=3.0,
            importance_sample_ratio=0.75,
            assigner=dict(
                type='HungarianAssigner',
                match_costs=[
                    dict(type='ClassificationCost', weight=2.0),
                    dict(
                        type='CrossEntropyLossCost',
                        weight=5.0,
                        use_sigmoid=True),
                    dict(
                        type='DiceCost',
                        weight=5.0,
                        pred_act=True,
                        eps=1.0)
                ])),
        # loss_decode=[
        #     # 用于 mask（区域）监督的 DiceLoss
        #     dict(
        #         type='DiceLoss',
        #         loss_name='loss_mask',
        #         loss_weight=0.4,
        #         ignore_index=None,
        #         naive_dice=True,
        #         eps=1),
        #
        #     # 用于类别监督的 CrossEntropyLoss
        #     dict(
        #         type='CrossEntropyLoss',  # ← 改这里！！！
        #         loss_name='loss_mask',
        #         use_sigmoid=True,
        #         loss_weight=0.4,
        #         class_weight=[0.39, 0.63, 0.60, 0.61])
        # ]),
        loss_decode=[
            dict(type='CrossEntropyLoss',
                 loss_name='loss_cls_ce',
                 loss_weight=2.0,
                 class_weight=[1.0] * num_classes ), #
            dict(type='CrossEntropyLoss',
                 use_sigmoid=True,
                 loss_name='loss_mask_ce',
                 loss_weight=5.0), #
            dict(type='DiceLoss',
                 naive_dice=True,
                 eps=1,
                 loss_name='loss_mask_dice',
                 loss_weight=5.0)
        ]),
    # model training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))  # yapf: disable

# 根据 NEU_ConvNeXt2_dappm_uperhead.py 修改 crop_size
crop_size = (240, 240)
data_root = 'data/NEU/'
dataset_type = 'NEUDataset'

# 根据 NEU_ConvNeXt2_dappm_uperhead.py 修改训练管道
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(reduce_zero_label=False, type='LoadAnnotations'),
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
    dict(type='PackSegInputs')
]

# 根据 NEU_ConvNeXt2_dappm_uperhead.py 修改测试管道
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(keep_ratio=True, scale=crop_size, type='Resize'),
    dict(reduce_zero_label=False, type='LoadAnnotations'),
    dict(type='PackSegInputs'),
]

# By default, models are trained on 4 GPUs with 8 images per GPU
# 根据 NEU_ConvNeXt2_dappm_uperhead.py 修改 dataloader 配置
train_dataloader = dict(
    batch_size=8,
    dataset=dict(
        data_prefix=dict(
            img_path='images/train', seg_map_path='annotations/train'),
        data_root=data_root,
        pipeline=train_pipeline,
        type=dataset_type),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='InfiniteSampler'))

val_dataloader = dict(
    batch_size=8, # ConvNeXt val_dataloader batch_size是8
    dataset=dict(
        data_prefix=dict(
            img_path='images/test', seg_map_path='annotations/test'),
        data_root=data_root,
        pipeline=test_pipeline,
        type=dataset_type),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
test_dataloader = val_dataloader

# 已删除重复的 pretrained 和 model 定义

# training schedule for 60k
# 根据 NEU_ConvNeXt2_dappm_uperhead.py 修改训练循环
train_cfg = dict(max_iters=13613, type='IterBasedTrainLoop', val_interval=454)
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=454, # ConvNeXt的间隔
        save_best='mPrecision', # ConvNeXt的保存依据
        max_keep_ckpts=1, # ConvNeXt的max_keep_ckpts
        rule='greater'),
    logger=dict(interval=50, log_metric_by_epoch=False, type='LoggerHook'), # 保持与ConvNeXt一致
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='SegVisualizationHook')) # 保持与ConvNeXt一致

# AdamW optimizer, no weight decay for position embedding & layer norm
# in backbone
# 根据 NEU_ConvNeXt2_dappm_uperhead.py 修改优化器
optim_wrapper = dict(
    # _delete_=True,
    type='OptimWrapper', # ConvNeXt使用OptimWrapper
    optimizer=dict(
        type='AdamW', lr=0.00005, weight_decay=0.01), # ConvNeXt的lr和weight_decay
    paramwise_cfg=dict(
        custom_keys={
            'img_encoder': dict(lr_mult=0.1, decay_mult=1.0), # SAN特有
            'pos_embed': dict(decay_mult=0.), # SAN特有
            'cls_token': dict(decay_mult=0.), # SAN特有
            'norm': dict(decay_mult=0.), # SAN特有
            'backbone': dict(lr_mult=0.05), # ConvNeXt的backbone lr_mult, 这里根据SAN的image_encoder调整
            'decode_head': dict(lr_mult=1.0), # ConvNeXt的decode_head lr_mult
            # 'auxiliary_head': dict(lr_mult=1.0) # SAN没有auxiliary_head
        }),
    # loss_scale='dynamic', # SAN特有，ConvNeXt没有
    clip_grad=dict(max_norm=35, norm_type=2)) # ConvNeXt的clip_grad

# 根据 NEU_ConvNeXt2_dappm_uperhead.py 修改学习率调度
param_scheduler = [
    dict(
        type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=454),
    dict(
        type='CosineAnnealingLR',
        T_max=13613, # ConvNeXt的T_max
        by_epoch=False,
        begin=454,
        end=13613)
]

default_scope = 'mmseg' # 保持一致
env_cfg = dict(
    cudnn_benchmark=True,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))

launcher = 'none'
load_from = None # 保持一致
log_level = 'INFO'
log_processor = dict(by_epoch=False)

resume = False # 保持一致
test_cfg = dict(type='TestLoop') # 保持一致
test_evaluator = dict( # 保持与ConvNeXt一致
    iou_metrics=[
        'mIoU',
        'mDice',
        'mFscore',
    ],
    nan_to_num=0.0,
    type='IoUMetric')

val_cfg = dict(type='ValLoop') # 保持一致
val_evaluator = test_evaluator # 保持一致

vis_backends = [
    dict(type='LocalVisBackend'),
]

# 根据 NEU_ConvNeXt2_dappm_uperhead.py 修改可视化后端为 Tensorboard
visualizer = dict(
    name='visualizer',
    type='SegLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend',
             save_dir='/gz-data/work_dirs/NEU_san_vit/tb_logs' # 修改日志目录
             )
    ])

work_dir = '/gz-data/work_dirs/NEU_san_vit' # 修改工作目录