from types import SimpleNamespace
from timm.models import create_model
from . import modeling_finetune
MAFW_CLASSES = [
    "anger",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise",
    "contempt",
    "anxiety",
    "helplessness",
    "disappointment",
]

def build_model(args):
    model = create_model(
        args.model,
        pretrained=False,
        num_classes=args.nb_classes,
        all_frames=args.num_frames * args.num_segments,
        tubelet_size=args.tubelet_size,
        drop_rate=0.0,
        drop_path_rate=0.0,
        attn_drop_rate=0.0,
        drop_block_rate=None,
        use_mean_pooling=args.use_mean_pooling,
        init_scale=args.init_scale,
        depth=args.depth,
        attn_type=args.attn_type,
        lg_region_size=args.lg_region_size,
        lg_first_attn_type=args.lg_first_attn_type,
        lg_third_attn_type=args.lg_third_attn_type,
        lg_attn_param_sharing_first_third=args.lg_attn_param_sharing_first_third,
        lg_attn_param_sharing_all=args.lg_attn_param_sharing_all,
        lg_classify_token_type=args.lg_classify_token_type,
        lg_no_second=args.lg_no_second,
        lg_no_third=args.lg_no_third,
    )
    return model


def default_inference_args():
    args = SimpleNamespace(
        nb_classes=11,
        class_names=tuple(MAFW_CLASSES),
        model="vit_base_dim512_no_depth_patch16_160",
        depth=16,
        num_frames=16,
        num_segments=1,
        sampling_rate=4,
        input_size=160,
        short_side_size=160,
        tubelet_size=2,
        test_num_segment=2,
        test_num_crop=2,
        attn_type="local_global",
        lg_region_size=(2, 5, 10),
        lg_first_attn_type="self",
        lg_third_attn_type="cross",
        lg_classify_token_type="region",
        lg_attn_param_sharing_first_third=False,
        lg_attn_param_sharing_all=False,
        lg_no_second=False,
        lg_no_third=False,
        use_mean_pooling=True,
        init_scale=0.001,
    )
    return args


