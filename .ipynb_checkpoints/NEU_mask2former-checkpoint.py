# _base_ = [ # 注释掉或删除原始的 _base_ 配置，因为我们要创建独立的配置文件
#     '../_base_/default_runtime.py', '../_base_/datasets/ade20k_640x640.py'
# ]


# Swin-Large 预训练模型权重 (来自 mask2former_swin-l-in22k-384x384-pre_8xb2-160k_ade20k-640x640.py 的基础配置)
pretrained = 'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/swin/swin_large_patch4_window12_384_22k_20220412-6580f57d.pth'  # noqa

# 调整 crop_size 以匹配您的数据集图像尺寸 240x240
crop_size = (240, 240)
data_root = 'data/NEU/' # 指定数据集根目录
dataset_type = 'NEUDataset' # 指定数据集类型

data_preprocessor = dict(
    type='SegDataPreProcessor',
    # mean 和 std 调整为 ConvNeXt 配置中的归一化值，然后乘以 255 转换回 0-255 范围
    mean=[0.485 * 255, 0.456 * 255, 0.406 * 255],
    std=[0.229 * 255, 0.224 * 255, 0.225 * 255],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=crop_size) # data_preprocessor 的尺寸与 crop_size 保持一致

# 调整 num_classes 为您的数据集类别数量
num_classes = 3
# Swin-Large 的深度配置
depths = [2, 2, 18, 2]


model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    backbone=dict(
        type='SwinTransformer',
        pretrain_img_size=384,
        embed_dims=192,  # Swin-Large 的 embed_dims
        depths=depths,
        num_heads=[6, 12, 24, 48], # Swin-Large 的 num_heads
        window_size=12,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.3,
        patch_norm=True,
        out_indices=(0, 1, 2, 3),
        with_cp=False,
        frozen_stages=-1,
        init_cfg=dict(type='Pretrained', checkpoint=pretrained)),
    decode_head=dict(
        type='Mask2FormerHead',
        in_channels=[192, 384, 768, 1536],
        strides=[4, 8, 16, 32],
        feat_channels=256,
        out_channels=256,
        num_classes=num_classes, # 使用新的类别数量
        num_queries=100,
        num_transformer_feat_level=3,
        align_corners=False,
        pixel_decoder=dict(
            type='mmdet.MSDeformAttnPixelDecoder',
            # in_channels=[192, 384, 768, 1536],  # 对应 Swin-Large 的输出通道
            # feat_channels=256,
            # out_channels=256,
            num_outs=3,
            norm_cfg=dict(type='GN', num_groups=32),
            act_cfg=dict(type='ReLU'),
            encoder=dict(  # DeformableDetrTransformerEncoder
                num_layers=6,
                layer_cfg=dict(  # DeformableDetrTransformerEncoderLayer
                    self_attn_cfg=dict(  # MultiScaleDeformableAttention
                        embed_dims=256,
                        num_heads=8,
                        num_levels=3,
                        num_points=4,
                        im2col_step=64,
                        dropout=0.0,
                        batch_first=True,
                        norm_cfg=None,
                        init_cfg=None),
                    ffn_cfg=dict(
                        embed_dims=256,
                        feedforward_channels=1024,
                        num_fcs=2,
                        ffn_drop=0.0,
                        act_cfg=dict(type='ReLU', inplace=True))),
                init_cfg=None),
            positional_encoding=dict(  # SinePositionalEncoding
                num_feats=128, normalize=True),
            init_cfg=None),
        enforce_decoder_input_project=False,
        positional_encoding=dict(  # SinePositionalEncoding
            num_feats=128, normalize=True),
        transformer_decoder=dict(  # Mask2FormerTransformerDecoder
            return_intermediate=True,
            num_layers=9,
            layer_cfg=dict(  # Mask2FormerTransformerDecoderLayer
                self_attn_cfg=dict(  # MultiheadAttention
                    embed_dims=256,
                    num_heads=8,
                    attn_drop=0.0,
                    proj_drop=0.0,
                    dropout_layer=None,
                    batch_first=True),
                cross_attn_cfg=dict(  # MultiheadAttention
                    embed_dims=256,
                    num_heads=8,
                    attn_drop=0.0,
                    proj_drop=0.0,
                    dropout_layer=None,
                    batch_first=True),
                ffn_cfg=dict(
                    embed_dims=256,
                    feedforward_channels=2048,
                    num_fcs=2,
                    act_cfg=dict(type='ReLU', inplace=True),
                    ffn_drop=0.0,
                    dropout_layer=None,
                    add_identity=True)),
            init_cfg=None),
        loss_cls=dict(
            type='mmdet.CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=2.0,
            reduction='mean',
            class_weight=[1.0] * num_classes + [0.1]

            ), # 沿用 ConvNeXt 的类别权重
        loss_mask=dict(
            type='mmdet.CrossEntropyLoss',
            use_sigmoid=True,
            reduction='mean',
            loss_weight=5.0),
        loss_dice=dict(
            type='mmdet.DiceLoss',
            use_sigmoid=True,
            activate=True,
            reduction='mean',
            naive_dice=True,
            eps=1.0,
            loss_weight=5.0),
        train_cfg=dict(
            num_points=12544,
            oversample_ratio=3.0,
            importance_sample_ratio=0.75,
            assigner=dict(
                type='mmdet.HungarianAssigner',
                match_costs=[
                    dict(type='mmdet.ClassificationCost', weight=2.0),
                    dict(
                        type='mmdet.CrossEntropyLossCost',
                        weight=5.0,
                        use_sigmoid=True),
                    dict(
                        type='mmdet.DiceCost',
                        weight=5.0,
                        pred_act=True,
                        eps=1.0)
                ]),
            sampler=dict(type='mmdet.MaskPseudoSampler'))),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

# 训练管线 (参照 NEU_ConvNeXt2_dappm_uperhead.py 修改)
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

# 测试管线 (参照 NEU_ConvNeXt2_dappm_uperhead.py 修改)
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(keep_ratio=True, scale=crop_size, type='Resize'),
    dict(reduce_zero_label=False, type='LoadAnnotations'),
    dict(type='PackSegInputs'),
]

# 数据加载器配置 (参照 NEU_ConvNeXt2_dappm_uperhead.py 修改)
train_dataloader = dict(
    batch_size=8, # ConvNeXt 的 batch_size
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
    batch_size=8, # ConvNeXt 的 batch_size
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

# 设置 backbone 等的 lr_mult 和 decay_mult (保持 Mask2Former 的详细设置，但 lr_mult 参照 ConvNeXt 调整)
backbone_norm_multi = dict(lr_mult=0.1, decay_mult=0.0)
backbone_embed_multi = dict(lr_mult=0.1, decay_mult=0.0)
embed_multi = dict(lr_mult=1.0, decay_mult=0.0)
custom_keys = {
    'backbone': dict(lr_mult=0.05, decay_mult=1.0), # 参照 ConvNeXt 的 backbone lr_mult
    'backbone.patch_embed.norm': backbone_norm_multi,
    'backbone.norm': backbone_norm_multi,
    'absolute_pos_embed': backbone_embed_multi,
    'relative_position_bias_table': backbone_embed_multi,
    'query_embed': embed_multi,
    'query_feat': embed_multi,
    'level_embed': embed_multi
}
custom_keys.update({
    f'backbone.stages.{stage_id}.blocks.{block_id}.norm': backbone_norm_multi
    for stage_id, num_blocks in enumerate(depths)
    for block_id in range(num_blocks)
})
custom_keys.update({
    f'backbone.stages.{stage_id}.downsample.norm': backbone_norm_multi
    for stage_id in range(len(depths) - 1)
})

# 优化器配置 (参照 NEU_ConvNeXt2_dappm_uperhead.py 修改)
optimizer = dict(
    type='AdamW', lr=0.00005, weight_decay=0.01, eps=1e-8, betas=(0.9, 0.999)) # 沿用 ConvNeXt 的 lr 和 weight_decay
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=optimizer,
    clip_grad=dict(max_norm=35, norm_type=2), # 沿用 ConvNeXt 的 clip_grad
    paramwise_cfg=dict(custom_keys=custom_keys, norm_decay_mult=0.0))

# 学习率调度器 (参照 NEU_ConvNeXt2_dappm_uperhead.py 修改)
param_scheduler = [
    dict(
        type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=454),
    dict(
        type='CosineAnnealingLR',
        T_max=13613, # 沿用 ConvNeXt 的 T_max
        by_epoch=False,
        begin=454,
        end=13613)
]

# 训练循环配置 (参照 NEU_ConvNeXt2_dappm_uperhead.py 修改)
train_cfg = dict(
    type='IterBasedTrainLoop', max_iters=13613, val_interval=454)

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=454, # 沿用 ConvNeXt 的间隔
        save_best='mPrecision', # 沿用 ConvNeXt 的保存依据
        max_keep_ckpts=1, # 沿用 ConvNeXt 的 max_keep_ckpts
        rule='greater'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))

# 自动缩放学习率 (保持不变)
auto_scale_lr = dict(enable=False, base_batch_size=16)

# 评估器配置 (参照 NEU_ConvNeXt2_dappm_uperhead.py 修改)
test_evaluator = dict(
    iou_metrics=[
        'mIoU',
        'mDice',
        'mFscore',
    ],
    nan_to_num=0.0,
    type='IoUMetric')
val_evaluator = test_evaluator

# 可视化后端 (参照 NEU_ConvNeXt2_dappm_uperhead.py 修改为 Tensorboard)
vis_backends = [
    dict(type='LocalVisBackend'),
]
visualizer = dict(
    name='visualizer',
    type='SegLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend',
             save_dir='/gz-data/work_dirs/NEU_mask2former/tb_logs' # 修改日志目录
             )
    ])

# 工作目录 (修改为 Mask2Former 专用)
work_dir = '/gz-data/work_dirs/NEU_mask2former'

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