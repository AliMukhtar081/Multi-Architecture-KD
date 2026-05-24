import torch


def get_confusion_data(model, loader, device, class_count):
    conf_tensor = torch.zeros(class_count, class_count, dtype=torch.int64)
    model.eval()
    with torch.no_grad():
        for image, target in loader:
            image = image.to(device)
            target = target.to(device)
            logits = model(image)
            pred = logits.argmax(dim=1)
            for now_target, now_pred in zip(target.view(-1), pred.view(-1)):
                conf_tensor[int(now_target), int(now_pred)] += 1
    return conf_tensor.tolist()
