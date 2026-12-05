"""
F-Cooper detector with Monte Carlo (MC) Dropout.

References:
-----------
Gal and Ghahramani (2016):
Dropout as a Bayesian Approximation:
Representing Model Uncertainty in Deep Learning.
https://proceedings.mlr.press/v48/gal16.html

Related 3D object detection implementation:
LiDAR-MIMO (2022).
https://github.com/mpitropov/LiDAR-MIMO

LiDAR-MIMO applies dropout inside the backbone.
In this thesis, dropout is applied after cooperative fusion and
before the classification and regression heads.

During training:
----------------
Dropout is automatically enabled by model.train().
It randomly sets some fused feature values to zero.
The model learns normally with dropout enabled.

During inference:
-----------------
The entire model is first set to evaluation mode.
Only the MC Dropout layer is switched back on.

Each forward pass uses a different random dropout mask,
which can produce different classification and regression predictions.

Since dropout is applied only after fusion, uncertainty is estimated
at the detection stage rather than throughout the entire network.

Optimized MC Dropout:
---------------------
Instead of running the entire network multiple times, feature
extraction and cooperative fusion are performed only once per scene.

The fused features are stored and reused for every MC pass,
provided that the layers before dropout produce the same features.

Only dropout and the detection heads are executed multiple times.
Each pass uses a new random dropout mask without changing the
original stored features.

This avoids repeating unnecessary computations and reduces
inference time while preserving the MC Dropout method.

Output:
-------
This model returns one classification and regression prediction
per call. The inference script collects multiple predictions and
calculates their mean, variance and observation noise contribution.
"""
import torch
import torch.nn as nn

from opencood.models.sub_modules.pillar_vfe import PillarVFE
from opencood.models.sub_modules.point_pillar_scatter import PointPillarScatter
from opencood.models.sub_modules.base_bev_backbone import BaseBEVBackbone
from opencood.models.sub_modules.fuse_utils import regroup
from opencood.models.sub_modules.downsample_conv import DownsampleConv
from opencood.models.sub_modules.naive_compress import NaiveCompressor
from opencood.models.sub_modules.f_cooper_fuse import SpatialFusion


class PointPillarFCooperMC(nn.Module):
    """Detect 3D objects using fused LiDAR features and MC dropout."""

    def __init__(self, args):
        """Build the baseline detector and configure the dropout probability."""

        super(PointPillarFCooperMC, self).__init__()
        self.max_cav = args['max_cav']
        # Pillar feature encoder
        self.pillar_vfe = PillarVFE(args['pillar_vfe'],
                                    num_point_features=4,
                                    voxel_size=args['voxel_size'],
                                    point_cloud_range=args['lidar_range'])
        self.scatter = PointPillarScatter(args['point_pillar_scatter'])
        self.backbone = BaseBEVBackbone(args['base_bev_backbone'], 64)
        # optional layer that makes the feature map smaller (faster)
        self.shrink_flag = False
        if 'shrink_header' in args:
            self.shrink_flag = True
            self.shrink_conv = DownsampleConv(args['shrink_header'])
        self.compression = False

        if args['compression'] > 0:
            self.compression = True
            self.naive_compressor = NaiveCompressor(256, args['compression'])

        self.fusion_net = SpatialFusion()
        # MC-Dropout: randomly drop individual fused feature elements.
        # The inference script must explicitly enable this layer for MC sampling.
        self.mc_dropout = nn.Dropout(
            p=args.get('mc_dropout_p', 0.2)
        )

        self.cls_head = nn.Conv2d(128 * 2, args['anchor_number'],
                                  kernel_size=1)
        self.reg_head = nn.Conv2d(128 * 2, 7 * args['anchor_number'],
                                  kernel_size=1)

        if args['backbone_fix']:
            self.backbone_fix()

    def backbone_fix(self):
        """
        Freeze the original detector parameters for fine-tuning.

        This disables parameter gradients, but does not freeze BatchNorm
        running statistics or change module training modes.
        """
        for p in self.pillar_vfe.parameters():
            p.requires_grad = False

        for p in self.scatter.parameters():
            p.requires_grad = False

        for p in self.backbone.parameters():
            p.requires_grad = False

        if self.compression:
            for p in self.naive_compressor.parameters():
                p.requires_grad = False
        if self.shrink_flag:
            for p in self.shrink_conv.parameters():
                p.requires_grad = False

        for p in self.cls_head.parameters():
            p.requires_grad = False
        for p in self.reg_head.parameters():
            p.requires_grad = False

    def extract_fused_features(self, data_dict):
        """
        Extract and combine BEV features before applying dropout.

        Parameters
        ----------
        data_dict : dict
            Input data from OpenCOOD, containing processed LiDAR data,
            the number of vehicles in each scene (record_len),
            and vehicle pose and prior information.

        Returns
        -------
        torch.Tensor
            Fused BEV feature map with shape [B, C, H, W], where:
                B: Batch size
                C: Number of feature channels (256 in this model)
                H: Feature map height
                W: Feature map width

            These features can be stored and reused during MC Dropout
            inference to avoid repeating feature extraction and fusion.
        """
        voxel_features = data_dict['processed_lidar']['voxel_features']
        voxel_coords = data_dict['processed_lidar']['voxel_coords']
        voxel_num_points = data_dict['processed_lidar']['voxel_num_points']
        record_len = data_dict['record_len']
        spatial_correction_matrix = data_dict['spatial_correction_matrix']

        # shape: B, max_cav, 3 (time delay, velocity, infra flag), 1, 1
        prior_encoding =\
            data_dict['prior_encoding'].unsqueeze(-1).unsqueeze(-1)

        batch_dict = {'voxel_features': voxel_features,
                      'voxel_coords': voxel_coords,
                      'voxel_num_points': voxel_num_points,
                      'record_len': record_len}
        # Encode the points in each occupied pillar.
        batch_dict = self.pillar_vfe(batch_dict)
        # Scatter pillar features into a BEV map for each vehicle.
        batch_dict = self.scatter(batch_dict)
        batch_dict = self.backbone(batch_dict)

        spatial_features_2d = batch_dict['spatial_features_2d']
        # make the feature map smaller to save memory
        if self.shrink_flag:
            spatial_features_2d = self.shrink_conv(spatial_features_2d)
        # optional feature compression
        if self.compression:
            spatial_features_2d = self.naive_compressor(spatial_features_2d)
        # Group vehicles by scene and take the element-wise maximum.
        fused_feature = self.fusion_net(spatial_features_2d, record_len)

        return fused_feature

    def predict_from_features(self, fused_feature):
        """
        Apply dropout and run the detection heads once using the stored
        fused features.

        During MC inference, only the mc_dropout layer is active in
        training mode. All other layers remain in evaluation mode.

        Each call randomly sets some feature values to zero and scales
        the remaining values by 1/(1-p), where p is the dropout probability.

        Both classification and regression heads receive the same
        modified features. The original stored features remain unchanged,
        allowing them to be reused for the next MC pass.

        Returns
        -------
        dict
            psm: Raw classification scores with shape [B, A, H, W].
            rm: Encoded bounding box predictions with shape [B, 7*A, H, W].

            B: Batch size
            A: Number of anchors per grid cell
            H: Feature map height
            W: Feature map width

        This function returns one prediction per call.
        The inference script collects multiple predictions and calculates
        their mean and variance.
        """
        dropped_feature = self.mc_dropout(fused_feature)
        psm = self.cls_head(dropped_feature)
        rm = self.reg_head(dropped_feature)
        return {'psm': psm, 'rm': rm}

    def forward(self, data_dict):
        """
        Run the complete model during training or inference.

        During training:
            model.train() enables dropout, and the model learns by
            updating its weights through backpropagation.

        During normal inference:
            model.eval() disables dropout, and the model makes a
            single prediction.

        During full MC Dropout inference:
            Only the MC Dropout layer is switched on.
            The entire model runs T times.

        During optimized MC Dropout inference:
            extract_fused_features() runs once to obtain fused features.
            predict_from_features() runs T times using these stored
            features with a different random dropout mask each time.

            T is the number of MC forward passes.

        The inference script decides which approach to use.
        The original training process remains unchanged.
        """
        fused_feature = self.extract_fused_features(data_dict)
        return self.predict_from_features(fused_feature)