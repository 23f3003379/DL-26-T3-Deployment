import segmentation_models_pytorch as smp


def build_model():
    return smp.Segformer(
        encoder_name="mit_b3",
        encoder_weights=None,
        in_channels=3,
        classes=4,
    )
