import cv2
import numpy as np
import torch
from typing import Tuple, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2

class HandwrittenNepaliPreprocessor:
    """Handwriting-specific image preprocessing for Nepali documents"""
    
    def __init__(self, height: int = 64, max_width: int = 2048):
        self.height = height
        self.max_width = max_width
        
    def correct_illumination(self, image: np.ndarray) -> np.ndarray:
        """Correct uneven background illumination"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Estimate background using morphological opening
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        background = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        
        # Subtract background and normalize
        corrected = cv2.subtract(background, gray)
        corrected = cv2.normalize(corrected, None, 0, 255, cv2.NORM_MINMAX)
        
        return corrected
    
    def enhance_strokes(self, image: np.ndarray) -> np.ndarray:
        """Enhance handwritten stroke contrast"""
        # CLAHE for local contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            l = clahe.apply(l)
            enhanced_lab = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
        else:
            enhanced = clahe.apply(image)
        
        return enhanced
    
    def remove_shadow(self, image: np.ndarray) -> np.ndarray:
        """Remove shadows from document images"""
        rgb_planes = cv2.split(image)
        result_planes = []
        
        for plane in rgb_planes:
            dilated_img = cv2.dilate(plane, np.ones((7, 7), np.uint8))
            bg_img = cv2.medianBlur(dilated_img, 21)
            diff_img = 255 - cv2.absdiff(plane, bg_img)
            norm_img = cv2.normalize(diff_img, None, alpha=0, beta=255, 
                                    norm_type=cv2.NORM_MINMAX)
            result_planes.append(norm_img)
        
        return cv2.merge(result_planes)
    
    def correct_skew(self, image: np.ndarray) -> np.ndarray:
        """Correct slight document skew"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Threshold and find contours
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        coords = np.column_stack(np.where(binary > 0))
        
        if len(coords) > 0:
            # Get angle using PCA
            mean = np.empty((0))
            mean, eigenvectors = cv2.PCACompute(coords.astype(np.float32), mean)
            angle = np.arctan2(eigenvectors[0, 1], eigenvectors[0, 0]) * (180 / np.pi)
            
            # Rotate if angle is significant
            if abs(angle) > 0.5:
                (h, w) = image.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                image = cv2.warpAffine(image, M, (w, h), 
                                      flags=cv2.INTER_CUBIC,
                                      borderMode=cv2.BORDER_REPLICATE)
        
        return image
    
    def resize_preserve_aspect(self, image: np.ndarray) -> np.ndarray:
        """Resize to fixed height while preserving aspect ratio"""
        h, w = image.shape[:2]
        aspect_ratio = w / h
        new_width = int(self.height * aspect_ratio)
        
        # Ensure width doesn't exceed maximum
        if new_width > self.max_width:
            new_width = self.max_width
            self.height = int(new_width / aspect_ratio)
        
        resized = cv2.resize(image, (new_width, self.height), 
                            interpolation=cv2.INTER_CUBIC)
        
        # Pad if necessary
        if new_width < self.max_width:
            pad_width = self.max_width - new_width
            if len(resized.shape) == 3:
                pad_shape = ((0, 0), (0, pad_width), (0, 0))
            else:
                pad_shape = ((0, 0), (0, pad_width))
            resized = np.pad(resized, pad_shape, mode='constant', constant_values=255)
        
        return resized
    
    def apply_denoising(self, image: np.ndarray) -> np.ndarray:
        """Apply mild denoising while preserving strokes"""
        if len(image.shape) == 3:
            denoised = cv2.fastNlMeansDenoisingColored(image, None, 3, 3, 7, 21)
        else:
            denoised = cv2.fastNlMeansDenoising(image, None, 3, 7, 21)
        
        return denoised
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Complete preprocessing pipeline"""
        # Convert to RGB if needed
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        
        # Apply preprocessing steps
        image = self.correct_illumination(image)
        # Ensure image is RGB after illumination correction (may return grayscale)
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        image = self.remove_shadow(image)
        image = self.correct_skew(image)
        image = self.enhance_strokes(image)
        # Ensure RGB again after stroke enhancement
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        image = self.apply_denoising(image)
        # Final RGB check before augmentation
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        image = self.resize_preserve_aspect(image)
        # Ensure RGB after resize
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        return image

class HandwritingAugmentation:
    """Augmentation pipeline for handwritten documents"""
    
    def __init__(self, training: bool = True):
        if training:
            self.transform = A.Compose([
                A.Rotate(limit=2, border_mode=cv2.BORDER_CONSTANT, value=255, p=0.5),
                A.ElasticTransform(alpha=1, sigma=10, alpha_affine=5, 
                                  border_mode=cv2.BORDER_CONSTANT, value=255, p=0.3),
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
                A.GaussNoise(var_limit=(5.0, 20.0), p=0.3),
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.3), p=0.3),
                A.ToFloat(),
                ToTensorV2(),
            ])
        else:
            self.transform = A.Compose([
                A.ToFloat(),
                ToTensorV2(),
            ])
    
    def __call__(self, image: np.ndarray) -> torch.Tensor:
        return self.transform(image=image)['image']