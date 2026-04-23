"""
Arquitectura SOTA (State of the Art) para Reconocimiento de Lenguaje de Señas Continuo.

Utiliza un Transformer Encoder para capturar las dependencias temporales de los 
1662 landmarks extraídos por MediaPipe Holistic (Pose + Rostro + Manos).
"""

import math
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, embedding_dim]
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class SignLanguageTransformer(nn.Module):
    """
    Modelo Transformer SOTA con Atención Especializada en Manos.
    Divide el vector de 1662 en Pose/Face y Manos para evitar confusiones.
    """
    def __init__(self, 
                 num_classes: int, 
                 input_dim: int = 1662, 
                 d_model: int = 256, 
                 nhead: int = 8, 
                 num_layers: int = 6,
                 dim_feedforward: int = 2048,
                 dropout: float = 0.2):
        super().__init__()
        
        # Dimensiones de MediaPipe Holistic:
        # Pose: 132 (33*4), Face: 1404 (468*3), LH: 63 (21*3), RH: 63 (21*3)
        self.pose_face_dim = 132 + 1404
        self.hands_dim = 63 + 63
        
        # Proyectores especializados
        self.pose_face_emb = nn.Sequential(
            nn.Linear(self.pose_face_dim, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU()
        )
        
        self.hands_emb = nn.Sequential(
            nn.Linear(self.hands_dim, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU()
        )
        
        # Fusión y reducción
        self.fusion = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Token CLS y Positional Encoding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch_size, seq_len, 1662]
        """
        batch_size = x.size(0)
        
        # Split features
        pf = x[:, :, :self.pose_face_dim]
        hands = x[:, :, self.pose_face_dim:]
        
        # Embeddings separados
        pf_e = self.pose_face_emb(pf)
        h_e = self.hands_emb(hands)
        
        # Concatenar y fusionar
        x = torch.cat((pf_e, h_e), dim=-1)
        x = self.fusion(x)
        
        # Transformer standard flow
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        
        return self.classifier(x[:, 0, :])

def crear_modelo_secuencial(num_classes: int, device=None, d_model: int = 256) -> nn.Module:
    """Crea y retorna la instancia del modelo Transformer."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignLanguageTransformer(num_classes=num_classes, d_model=d_model).to(device)
    total = sum(p.numel() for p in model.parameters())
    print(f"  [Transformer] Modelo creado con {total:,} parámetros | {device}")
    return model
