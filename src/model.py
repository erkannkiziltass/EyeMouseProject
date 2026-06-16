"""
GazeNet - Göz Bakış Yönü Tahmin CNN Modeli
MPIIGaze makalesine dayalı basitleştirilmiş CNN mimarisi.
Input: 1×36×60 grayscale göz patch
Output: 2D gaze direction (theta, phi)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GazeNet(nn.Module):
    """
    Göz bakış yönü tahmini için CNN modeli.

    Mimari:
        Conv2D(1, 20, 5×5) -> ReLU -> MaxPool(2×2)
        Conv2D(20, 50, 5×5) -> ReLU -> MaxPool(2×2)
        Flatten
        FC(50*6*12, 500) -> ReLU -> Dropout(0.5)
        FC(500, 2)  -> (theta, phi) çıkışı
    """

    def __init__(self):
        super(GazeNet, self).__init__()

        # Convolutional katmanlar
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=20,
            kernel_size=5,
            stride=1,
            padding=0
        )
        self.conv2 = nn.Conv2d(
            in_channels=20,
            out_channels=50,
            kernel_size=5,
            stride=1,
            padding=0
        )

        # Pooling katmanı
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Flatten sonrası boyut hesaplama:
        # Input: 1×36×60
        # Conv1 (5×5): 1×32×56 -> Pool: 1×16×28
        # Conv2 (5×5): 50×12×24 -> Pool: 50×6×12
        # Flatten: 50 * 6 * 12 = 3600

        # Fully connected katmanlar
        self.fc1 = nn.Linear(50 * 6 * 12, 500)
        self.fc2 = nn.Linear(500, 2)

        # Dropout
        self.dropout = nn.Dropout(p=0.5)

        # Ağırlık başlatma
        self._initialize_weights()

    def _initialize_weights(self):
        """He initialization uygular."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        İleri yayılım.

        Args:
            x: Tensor (batch_size, 1, 36, 60) - grayscale göz patch

        Returns:
            gaze: Tensor (batch_size, 2) - (theta, phi) radyan
        """
        # Conv1 -> ReLU -> Pool
        x = self.pool(F.relu(self.conv1(x)))

        # Conv2 -> ReLU -> Pool
        x = self.pool(F.relu(self.conv2(x)))

        # Flatten
        x = x.view(x.size(0), -1)

        # FC1 -> ReLU -> Dropout
        x = self.dropout(F.relu(self.fc1(x)))

        # FC2 (çıkış)
        x = self.fc2(x)

        return x


class GazeNetImproved(nn.Module):
    """
    Geliştirilmiş GazeNet modeli - BatchNorm ve daha derin yapı.
    Daha yüksek doğruluk için kullanılabilir.
    """

    def __init__(self):
        super(GazeNetImproved, self).__init__()

        self.features = nn.Sequential(
            # Blok 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Blok 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Blok 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        # Flatten sonrası boyut: 128 * 4 * 7 = 3584
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 4 * 7, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def angular_error(pred, target):
    """
    Açısal hata hesaplama (derece cinsinden).
    Gaze yönünü 3D vektöre çevirip aralarındaki açıyı hesaplar.

    Args:
        pred: (batch, 2) - tahmin edilen (theta, phi)
        target: (batch, 2) - gerçek (theta, phi)

    Returns:
        mean_error: ortalama açısal hata (derece)
    """
    # 2D açıları 3D birim vektöre dönüştür
    def to_3d(angles):
        theta = angles[:, 0]
        phi = angles[:, 1]
        x = -torch.cos(theta) * torch.sin(phi)
        y = -torch.sin(theta)
        z = -torch.cos(theta) * torch.cos(phi)
        return torch.stack([x, y, z], dim=1)

    pred_3d = to_3d(pred)
    target_3d = to_3d(target)

    # İç çarpım
    dot_product = torch.sum(pred_3d * target_3d, dim=1)
    dot_product = torch.clamp(dot_product, -1.0, 1.0)

    # Açısal hata (radyan -> derece)
    error_rad = torch.acos(dot_product)
    error_deg = error_rad * 180.0 / 3.14159265358979

    return error_deg.mean()


if __name__ == "__main__":
    # Model testi
    print("GazeNet Model Testi")
    print("=" * 50)

    model = GazeNet()
    print(f"\nModel Yapısı:\n{model}")

    # Parametre sayısı
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nToplam Parametre: {total_params:,}")
    print(f"Eğitilebilir Parametre: {trainable_params:,}")

    # Dummy input ile test
    dummy_input = torch.randn(4, 1, 36, 60)
    output = model(dummy_input)
    print(f"\nInput boyutu: {dummy_input.shape}")
    print(f"Output boyutu: {output.shape}")
    print(f"Output değerleri (ilk örnek): theta={output[0, 0]:.4f}, phi={output[0, 1]:.4f}")

    # Angular error testi
    pred = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    target = torch.tensor([[0.15, 0.25], [0.28, 0.38]])
    error = angular_error(pred, target)
    print(f"\nAçısal hata testi: {error:.2f}°")

    print("\n" + "=" * 50)
    print("GazeNetImproved Model Testi")
    model2 = GazeNetImproved()
    total_params2 = sum(p.numel() for p in model2.parameters())
    print(f"Toplam Parametre: {total_params2:,}")
    output2 = model2(dummy_input)
    print(f"Output boyutu: {output2.shape}")

    print("\nModel testi başarılı!")
