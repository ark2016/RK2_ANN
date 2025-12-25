import torch
import re

def merge_lora_weights(state_dict, lora_rank, lora_alpha):
    """
    Merge LoRA weights (A, B matrices) into base weights.
    W' = W + (alpha/rank) * B @ A
    """
    merged_state_dict = {}
    scaling = lora_alpha / lora_rank
    base_layers = {}
    lora_a_layers = {}
    lora_b_layers = {}

    for key in state_dict.keys():
        if '.base_layer.' in key:
            base_key = key.replace('.base_layer', '')
            base_layers[base_key] = key
        elif '.lora_A.default.' in key:
            base_key = key.replace('.lora_A.default', '')
            lora_a_layers[base_key] = key
        elif '.lora_B.default.' in key:
            base_key = key.replace('.lora_B.default', '')
            lora_b_layers[base_key] = key
        else:
            if 'base_model.model.' in key:
                clean_key = key.replace('base_model.model.', '')
                merged_state_dict[clean_key] = state_dict[key]

    for base_key in base_layers:
        base_weight = state_dict[base_layers[base_key]]
        if base_key in lora_a_layers and base_key in lora_b_layers:
            lora_a = state_dict[lora_a_layers[base_key]]
            lora_b = state_dict[lora_b_layers[base_key]]
            if len(base_weight.shape) == 4:
                delta = torch.einsum('orhw,rihw->oihw', lora_b, lora_a)
                delta = scaling * delta
            elif len(base_weight.shape) == 2:
                delta = scaling * (lora_b @ lora_a)
            else:
                raise ValueError(f"Unsupported weight shape: {base_weight.shape}")
            merged_weight = base_weight + delta
            clean_key = base_key.replace('base_model.model.', '')
            merged_state_dict[clean_key] = merged_weight
            print(f"Merged LoRA: {clean_key} (shape: {merged_weight.shape})")
        else:
            clean_key = base_key.replace('base_model.model.', '')
            merged_state_dict[clean_key] = base_weight
    return merged_state_dict


def extract_weights(model_path='model.pth', output_path='bioclip_merged.pth'):
    print(f"Loading {model_path}...")
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['model_state_dict']
    lora_rank = checkpoint.get('lora_rank', 32)
    lora_alpha = checkpoint.get('lora_alpha', 64)
    num_classes = checkpoint.get('num_classes', 50)
    embed_dim = checkpoint.get('embed_dim', 768)
    print(f"LoRA config: rank={lora_rank}, alpha={lora_alpha}")
    print(f"Num classes: {num_classes}, Embed dim: {embed_dim}")
    visual_state_dict = {}
    classifier_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith('model.visual.'):
            visual_key = key.replace('model.visual.', '')
            visual_state_dict[visual_key] = value
        elif key.startswith('classifier.'):
            classifier_state_dict[key] = value
    print(f"\nMerging LoRA weights for visual encoder...")
    merged_visual = merge_lora_weights(visual_state_dict, lora_rank, lora_alpha)
    output_checkpoint = {
        'visual_state_dict': merged_visual,
        'classifier_state_dict': classifier_state_dict,
        'num_classes': num_classes,
        'embed_dim': embed_dim,
    }
    torch.save(output_checkpoint, output_path)
    print(f"\nSaved merged weights to {output_path}")
    print(f"Visual encoder keys: {len(merged_visual)}")
    print(f"Classifier keys: {len(classifier_state_dict)}")
    return output_checkpoint

if __name__ == "__main__":
    extract_weights()
