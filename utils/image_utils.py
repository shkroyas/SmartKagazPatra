import cv2
import numpy as np
from PIL import Image, ImageOps, ImageFilter, ImageEnhance
from typing import Tuple, Optional, List, Union
import random
import math

class ImagePreprocessor:
    """Image preprocessing utilities for handwritten documents"""
    
    @staticmethod
    def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
        """Convert image to grayscale"""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return image
    
    @staticmethod
    def correct_illumination(image: np.ndarray, kernel_size: int = 31) -> np.ndarray:
        """Correct uneven illumination using morphological operations"""
        gray = ImagePreprocessor.convert_to_grayscale(image)
        
        # Estimate background using morphological opening
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        background = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        
        # Subtract background
        corrected = cv2.subtract(background, gray)
        corrected = cv2.normalize(corrected, None, 0, 255, cv2.NORM_MINMAX)
        
        return corrected
    
    @staticmethod
    def remove_shadows(image: np.ndarray) -> np.ndarray:
        """Remove shadows from document image"""
        if len(image.shape) == 2:
            # Grayscale image
            dilated = cv2.dilate(image, np.ones((7, 7), np.uint8))
            background = cv2.medianBlur(dilated, 21)
            diff = 255 - cv2.absdiff(image, background)
            return cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
        else:
            # Color image
            rgb_planes = cv2.split(image)
            result_planes = []
            
            for plane in rgb_planes:
                dilated = cv2.dilate(plane, np.ones((7, 7), np.uint8))
                background = cv2.medianBlur(dilated, 21)
                diff = 255 - cv2.absdiff(plane, background)
                result_planes.append(diff)
            
            return cv2.merge(result_planes)
    
    @staticmethod
    def enhance_contrast(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
        """Enhance contrast using CLAHE"""
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
            l = clahe.apply(l)
            
            enhanced_lab = cv2.merge([l, a, b])
            return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
        else:
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
            return clahe.apply(image)
    
    @staticmethod
    def denoise(image: np.ndarray, strength: float = 10.0) -> np.ndarray:
        """Apply non-local means denoising"""
        if len(image.shape) == 3:
            return cv2.fastNlMeansDenoisingColored(
                image, None, strength, strength, 7, 21
            )
        else:
            return cv2.fastNlMeansDenoising(
                image, None, strength, 7, 21
            )
    
    @staticmethod
    def correct_skew(image: np.ndarray, max_angle: float = 5.0) -> np.ndarray:
        """Correct document skew using Hough transform"""
        gray = ImagePreprocessor.convert_to_grayscale(image)
        
        # Threshold image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find lines using Hough transform
        lines = cv2.HoughLinesP(
            binary, 1, np.pi / 180, threshold=100,
            minLineLength=gray.shape[1] // 2, maxLineGap=20
        )
        
        if lines is None:
            return image
        
        # Calculate angles
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 - x1 != 0:
                angle = np.degrees(np.arctan((y2 - y1) / (x2 - x1)))
                if abs(angle) < max_angle:
                    angles.append(angle)
        
        if not angles:
            return image
        
        # Calculate median angle
        median_angle = np.median(angles)
        
        if abs(median_angle) < 0.5:  # Skip if angle is very small
            return image
        
        # Rotate image
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        
        M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        rotated = cv2.warpAffine(
            image, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
        
        return rotated
    
    @staticmethod
    def thin_strokes(image: np.ndarray, iterations: int = 1) -> np.ndarray:
        """Thin handwritten strokes using morphological operations"""
        gray = ImagePreprocessor.convert_to_grayscale(image)
        
        # Invert if needed (assuming dark text on light background)
        if np.mean(gray) > 127:
            gray = 255 - gray
        
        # Apply thinning
        thinned = cv2.ximgproc.thinning(gray, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
        
        # Restore original intensity range
        thinned = cv2.normalize(thinned, None, 0, 255, cv2.NORM_MINMAX)
        
        return thinned
    
    @staticmethod
    def normalize_size(image: np.ndarray, 
                      target_height: int = 64,
                      max_width: int = 2048) -> np.ndarray:
        """Normalize image size while preserving aspect ratio"""
        h, w = image.shape[:2]
        
        # Calculate new width based on aspect ratio
        aspect_ratio = w / h
        new_width = int(target_height * aspect_ratio)
        
        # Cap maximum width
        if new_width > max_width:
            new_width = max_width
            target_height = int(new_width / aspect_ratio)
        
        # Resize image
        resized = cv2.resize(
            image, (new_width, target_height),
            interpolation=cv2.INTER_CUBIC
        )
        
        # Pad if necessary
        if new_width < max_width:
            pad_width = max_width - new_width
            
            if len(resized.shape) == 3:
                # Color image
                pad_shape = ((0, 0), (0, pad_width), (0, 0))
            else:
                # Grayscale image
                pad_shape = ((0, 0), (0, pad_width))
            
            resized = np.pad(
                resized, pad_shape, 
                mode='constant', constant_values=255
            )
        
        return resized
    
    @staticmethod
    def apply_full_pipeline(image: np.ndarray,
                           target_height: int = 64,
                           max_width: int = 2048) -> np.ndarray:
        """Apply full preprocessing pipeline"""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            processed = ImagePreprocessor.convert_to_grayscale(image)
        else:
            processed = image.copy()
        
        # Apply preprocessing steps
        processed = ImagePreprocessor.correct_illumination(processed)
        processed = ImagePreprocessor.remove_shadows(processed)
        processed = ImagePreprocessor.correct_skew(processed)
        processed = ImagePreprocessor.enhance_contrast(processed)
        processed = ImagePreprocessor.denoise(processed, strength=7.0)
        
        # Normalize size
        processed = ImagePreprocessor.normalize_size(
            processed, target_height, max_width
        )
        
        return processed

class ImageAugmenter:
    """Data augmentation for handwritten documents"""
    
    @staticmethod
    def random_rotation(image: np.ndarray, 
                       max_angle: float = 2.0) -> np.ndarray:
        """Apply random rotation within small range"""
        angle = random.uniform(-max_angle, max_angle)
        
        if abs(angle) < 0.1:
            return image
        
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            image, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255  # White background
        )
        
        return rotated
    
    @staticmethod
    def elastic_distortion(image: np.ndarray,
                          alpha: float = 1,
                          sigma: float = 10,
                          alpha_affine: float = 5) -> np.ndarray:
        """Apply elastic distortion (very mild for handwriting)"""
        random_state = np.random.RandomState(None)
        
        shape = image.shape
        shape_size = shape[:2]
        
        # Random affine
        center_square = np.float32(shape_size) // 2
        square_size = min(shape_size) // 3
        
        pts1 = np.float32([
            center_square + square_size,
            center_square + square_size * np.array([1, -1]),
            center_square + square_size * np.array([-1, 1])
        ])
        
        pts2 = pts1 + random_state.uniform(
            -alpha_affine, alpha_affine, size=pts1.shape
        ).astype(np.float32)
        
        M = cv2.getAffineTransform(pts1, pts2)
        image = cv2.warpAffine(
            image, M, shape_size[::-1],
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255
        )
        
        # Generate random displacement fields
        dx = random_state.rand(*shape_size) * 2 - 1
        dy = random_state.rand(*shape_size) * 2 - 1
        
        # Apply Gaussian filter
        dx = cv2.GaussianBlur(dx, (0, 0), sigma)
        dy = cv2.GaussianBlur(dy, (0, 0), sigma)
        
        # Scale displacement
        dx = (dx * alpha).astype(np.float32)
        dy = (dy * alpha).astype(np.float32)
        
        # Create meshgrid
        x, y = np.meshgrid(np.arange(shape_size[1]), np.arange(shape_size[0]))
        
        # Apply displacement
        map_x = np.float32(x + dx)
        map_y = np.float32(y + dy)
        
        # Remap image
        distorted = cv2.remap(
            image, map_x, map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255
        )
        
        return distorted
    
    @staticmethod
    def stroke_thickness_variation(image: np.ndarray,
                                  min_factor: float = 0.9,
                                  max_factor: float = 1.1) -> np.ndarray:
        """Simulate variation in stroke thickness"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Random thickness factor
        factor = random.uniform(min_factor, max_factor)
        
        # Apply erosion/dilation based on factor
        kernel = np.ones((2, 2), np.uint8)
        
        if factor < 1.0:
            # Thinner strokes (erosion)
            iterations = int(2 * (1.0 - factor))
            processed = cv2.erode(gray, kernel, iterations=iterations)
        else:
            # Thicker strokes (dilation)
            iterations = int(2 * (factor - 1.0))
            processed = cv2.dilate(gray, kernel, iterations=iterations)
        
        # Restore original format
        if len(image.shape) == 3:
            processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
        
        return processed
    
    @staticmethod
    def simulate_ink_fading(image: np.ndarray,
                           min_fade: float = 0.8,
                           max_fade: float = 1.0) -> np.ndarray:
        """Simulate ink fading/variation"""
        fade_factor = random.uniform(min_fade, max_fade)
        
        # Convert to float for processing
        image_float = image.astype(np.float32) / 255.0
        
        # Apply fading (reduce contrast)
        faded = image_float * fade_factor + (1 - fade_factor) * 0.5
        
        # Clip and convert back
        faded = np.clip(faded * 255, 0, 255).astype(np.uint8)
        
        return faded
    
    @staticmethod
    def add_paper_texture(image: np.ndarray,
                         texture_intensity: float = 0.05) -> np.ndarray:
        """Add paper texture noise"""
        h, w = image.shape[:2]
        
        # Generate Perlin-like noise
        noise = np.random.randn(h, w).astype(np.float32)
        
        # Apply Gaussian blur for texture
        kernel_size = random.randint(3, 7)
        noise = cv2.GaussianBlur(noise, (kernel_size, kernel_size), 0)
        
        # Normalize and scale
        noise = (noise - noise.min()) / (noise.max() - noise.min())
        noise = noise * texture_intensity
        
        # Apply noise
        if len(image.shape) == 3:
            noise = np.stack([noise] * 3, axis=-1)
        
        image_float = image.astype(np.float32) / 255.0
        noisy = image_float + noise
        noisy = np.clip(noisy, 0, 1)
        
        return (noisy * 255).astype(np.uint8)
    
    @staticmethod
    def random_brightness_contrast(image: np.ndarray,
                                  brightness_range: Tuple[float, float] = (-0.1, 0.1),
                                  contrast_range: Tuple[float, float] = (-0.1, 0.1)) -> np.ndarray:
        """Randomly adjust brightness and contrast"""
        brightness = random.uniform(*brightness_range)
        contrast = random.uniform(*contrast_range)
        
        # Convert to float
        img_float = image.astype(np.float32) / 255.0
        
        # Adjust brightness
        if brightness != 0:
            img_float = img_float + brightness
            img_float = np.clip(img_float, 0, 1)
        
        # Adjust contrast
        if contrast != 0:
            mean = np.mean(img_float)
            img_float = mean + (img_float - mean) * (1 + contrast)
            img_float = np.clip(img_float, 0, 1)
        
        return (img_float * 255).astype(np.uint8)
    
    @staticmethod
    def apply_random_augmentations(image: np.ndarray,
                                  augmentations: List[str] = None) -> np.ndarray:
        """Apply random augmentations based on configuration"""
        if augmentations is None:
            augmentations = [
                'rotation', 'elastic', 'brightness_contrast',
                'stroke_thickness', 'ink_fading', 'paper_texture'
            ]
        
        augmented = image.copy()
        
        for aug in augmentations:
            if random.random() > 0.5:  # 50% chance for each augmentation
                continue
            
            if aug == 'rotation':
                augmented = ImageAugmenter.random_rotation(augmented)
            elif aug == 'elastic':
                augmented = ImageAugmenter.elastic_distortion(
                    augmented, alpha=1, sigma=10, alpha_affine=5
                )
            elif aug == 'brightness_contrast':
                augmented = ImageAugmenter.random_brightness_contrast(augmented)
            elif aug == 'stroke_thickness':
                augmented = ImageAugmenter.stroke_thickness_variation(augmented)
            elif aug == 'ink_fading':
                augmented = ImageAugmenter.simulate_ink_fading(augmented)
            elif aug == 'paper_texture':
                augmented = ImageAugmenter.add_paper_texture(augmented)
        
        return augmented

class ImageQualityMetrics:
    """Metrics for assessing image quality"""
    
    @staticmethod
    def calculate_sharpness(image: np.ndarray) -> float:
        """Calculate image sharpness using Laplacian variance"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Calculate Laplacian
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        
        # Return variance
        return laplacian.var()
    
    @staticmethod
    def calculate_contrast(image: np.ndarray) -> float:
        """Calculate image contrast"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Calculate standard deviation of pixel intensities
        return np.std(gray)
    
    @staticmethod
    def calculate_brightness(image: np.ndarray) -> float:
        """Calculate image brightness"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        return np.mean(gray)
    
    @staticmethod
    def calculate_noise_level(image: np.ndarray) -> float:
        """Estimate noise level in image"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Calculate noise using wavelet transform (simplified)
        # Apply Gaussian blur and compare with original
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        diff = np.abs(gray.astype(np.float32) - blurred.astype(np.float32))
        
        return np.mean(diff)
    
    @staticmethod
    def get_all_metrics(image: np.ndarray) -> dict[str, float]:
        """Get all image quality metrics"""
        return {
            'sharpness': ImageQualityMetrics.calculate_sharpness(image),
            'contrast': ImageQualityMetrics.calculate_contrast(image),
            'brightness': ImageQualityMetrics.calculate_brightness(image),
            'noise_level': ImageQualityMetrics.calculate_noise_level(image)
        }

class ImageVisualization:
    """Utilities for image visualization"""
    
    @staticmethod
    def create_comparison_grid(images: List[np.ndarray],
                              titles: List[str] = None,
                              cols: int = 3,
                              figsize: Tuple[int, int] = (15, 10)) -> np.ndarray:
        """Create a grid comparison of images"""
        import matplotlib.pyplot as plt
        
        n_images = len(images)
        rows = (n_images + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = axes.flatten() if n_images > 1 else [axes]
        
        for i, (img, ax) in enumerate(zip(images, axes)):
            if len(img.shape) == 2:
                ax.imshow(img, cmap='gray')
            else:
                ax.imshow(img)
            
            if titles and i < len(titles):
                ax.set_title(titles[i])
            
            ax.axis('off')
        
        # Hide empty subplots
        for i in range(n_images, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def overlay_text_on_image(image: np.ndarray,
                            text: str,
                            position: Tuple[int, int] = (10, 30),
                            font_scale: float = 0.7,
                            color: Tuple[int, int, int] = (255, 0, 0),
                            thickness: int = 2) -> np.ndarray:
        """Overlay text on image for visualization"""
        img_copy = image.copy()
        
        if len(img_copy.shape) == 2:
            img_copy = cv2.cvtColor(img_copy, cv2.COLOR_GRAY2RGB)
        
        cv2.putText(img_copy, text, position,
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                   color, thickness, cv2.LINE_AA)
        
        return img_copy
    
    @staticmethod
    def create_attention_heatmap(image: np.ndarray,
                                attention_weights: np.ndarray,
                                alpha: float = 0.5) -> np.ndarray:
        """Create attention heatmap overlay"""
        # Resize attention weights to match image
        h, w = image.shape[:2]
        attention_resized = cv2.resize(
            attention_weights, (w, h),
            interpolation=cv2.INTER_CUBIC
        )
        
        # Normalize attention weights
        attention_norm = (attention_resized - attention_resized.min())
        if attention_norm.max() > 0:
            attention_norm = attention_norm / attention_norm.max()
        
        # Apply colormap
        heatmap = cv2.applyColorMap(
            (attention_norm * 255).astype(np.uint8),
            cv2.COLORMAP_JET
        )
        
        # Overlay on image
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
        
        return overlay