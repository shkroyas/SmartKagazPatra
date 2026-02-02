import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
import torch
import seaborn as sns
from PIL import Image
import cv2
import io
from datetime import datetime

class TrainingVisualizer:
    """Visualize training metrics and results"""
    
    @staticmethod
    def plot_training_history(train_losses: List[float],
                             val_losses: List[float],
                             train_accs: List[float] = None,
                             val_accs: List[float] = None,
                             save_path: Optional[str] = None):
        """Plot training history"""
        fig, axes = plt.subplots(1, 2 if train_accs is not None else 1, 
                                figsize=(12, 5))
        
        if train_accs is not None:
            ax1, ax2 = axes
        else:
            ax1 = axes
        
        # Plot losses
        epochs = range(1, len(train_losses) + 1)
        
        ax1.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
        ax1.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot accuracies if provided
        if train_accs is not None:
            ax2.plot(epochs, train_accs, 'b-', label='Train Accuracy', linewidth=2)
            ax2.plot(epochs, val_accs, 'r-', label='Validation Accuracy', linewidth=2)
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Accuracy')
            ax2.set_title('Training and Validation Accuracy')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_metrics_comparison(metrics_dict: Dict[str, Dict[str, float]],
                               metric_name: str,
                               save_path: Optional[str] = None):
        """Compare metrics across different models or configurations"""
        models = list(metrics_dict.keys())
        values = [metrics[metric_name] for metrics in metrics_dict.values()]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(models, values, color='skyblue', edgecolor='black')
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.4f}', ha='center', va='bottom')
        
        plt.xlabel('Model')
        plt.ylabel(metric_name.replace('_', ' ').title())
        plt.title(f'{metric_name.replace("_", " ").title()} Comparison')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_error_analysis(error_stats: Dict[str, Any],
                           save_path: Optional[str] = None):
        """Plot error analysis results"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        # 1. Error type distribution
        error_types = ['Insertions', 'Deletions', 'Substitutions']
        error_counts = [
            error_stats.get('insertion_errors', 0),
            error_stats.get('deletion_errors', 0),
            error_stats.get('substitution_errors', 0)
        ]
        
        axes[0].pie(error_counts, labels=error_types, autopct='%1.1f%%',
                   colors=['lightcoral', 'lightblue', 'lightgreen'])
        axes[0].set_title('Error Type Distribution')
        
        # 2. Character error rates (top N)
        if 'character_errors' in error_stats:
            char_errors = error_stats['character_errors']
            top_chars = list(char_errors.keys())[:10]
            top_counts = [char_errors[char] for char in top_chars]
            
            axes[1].barh(top_chars, top_counts, color='salmon')
            axes[1].set_xlabel('Error Count')
            axes[1].set_title('Top 10 Error-Prone Characters')
            axes[1].invert_yaxis()
        
        # 3. Confusion matrix preview
        if 'confusions' in error_stats:
            confusions = error_stats['confusions']
            top_confusions = list(confusions.items())[:10]
            
            confusion_pairs = [pair[0] for pair in top_confusions]
            confusion_counts = [pair[1] for pair in top_confusions]
            
            axes[2].barh(confusion_pairs, confusion_counts, color='lightblue')
            axes[2].set_xlabel('Count')
            axes[2].set_title('Top 10 Confusions')
            axes[2].invert_yaxis()
        
        # 4. Error rate over time/sequence
        if 'error_rates_by_position' in error_stats:
            positions = list(range(len(error_stats['error_rates_by_position'])))
            rates = error_stats['error_rates_by_position']
            
            axes[3].plot(positions, rates, 'r-', linewidth=2)
            axes[3].set_xlabel('Sequence Position')
            axes[3].set_ylabel('Error Rate')
            axes[3].set_title('Error Rate by Position')
            axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

class AttentionVisualizer:
    """Visualize attention weights"""
    
    @staticmethod
    def plot_attention_weights(attention_weights: np.ndarray,
                              input_tokens: List[str] = None,
                              output_tokens: List[str] = None,
                              save_path: Optional[str] = None):
        """Plot attention weights as heatmap"""
        plt.figure(figsize=(12, 8))
        
        sns.heatmap(attention_weights,
                   cmap='YlOrRd',
                   square=True,
                   cbar_kws={'shrink': 0.8})
        
        if input_tokens is not None:
            plt.yticks(np.arange(len(input_tokens)) + 0.5, input_tokens,
                      rotation=0, fontsize=8)
        
        if output_tokens is not None:
            plt.xticks(np.arange(len(output_tokens)) + 0.5, output_tokens,
                      rotation=90, fontsize=8)
        
        plt.xlabel('Output Tokens')
        plt.ylabel('Input Tokens')
        plt.title('Attention Weights')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def visualize_multihead_attention(attention_weights: torch.Tensor,
                                     num_heads: int,
                                     save_path: Optional[str] = None):
        """Visualize multi-head attention"""
        # attention_weights shape: (num_heads, seq_len, seq_len)
        fig, axes = plt.subplots(1, num_heads, figsize=(4 * num_heads, 4))
        
        if num_heads == 1:
            axes = [axes]
        
        for i in range(num_heads):
            ax = axes[i]
            im = ax.imshow(attention_weights[i].cpu().numpy(),
                          cmap='YlOrRd', aspect='auto')
            ax.set_title(f'Head {i+1}')
            ax.set_xlabel('Key')
            ax.set_ylabel('Query')
            
            if i == num_heads - 1:
                plt.colorbar(im, ax=ax, shrink=0.8)
        
        plt.suptitle('Multi-Head Attention Weights')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def create_attention_gif(attention_weights_sequence: List[np.ndarray],
                            output_path: str,
                            fps: int = 5):
        """Create GIF of attention evolution"""
        import imageio
        
        frames = []
        
        for i, weights in enumerate(attention_weights_sequence):
            fig, ax = plt.subplots(figsize=(8, 6))
            
            im = ax.imshow(weights, cmap='YlOrRd', aspect='auto')
            ax.set_title(f'Step {i+1}')
            ax.set_xlabel('Input Positions')
            ax.set_ylabel('Decoder Positions')
            plt.colorbar(im, ax=ax, shrink=0.8)
            plt.tight_layout()
            
            # Save figure to buffer
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
            buf.seek(0)
            
            # Read image from buffer
            img = Image.open(buf)
            frames.append(np.array(img))
            
            plt.close()
        
        # Save as GIF
        imageio.mimsave(output_path, frames, fps=fps)
        
        return output_path

class OCRResultVisualizer:
    """Visualize OCR results with comparisons"""
    
    @staticmethod
    def visualize_prediction_comparison(image: np.ndarray,
                                       ground_truth: str,
                                       prediction: str,
                                       save_path: Optional[str] = None):
        """Visualize OCR prediction compared to ground truth"""
        from difflib import ndiff
        
        # Calculate differences
        diff = list(ndiff(ground_truth, prediction))
        
        # Create formatted text with colors
        gt_formatted = []
        pred_formatted = []
        
        for d in diff:
            if d[0] == ' ':
                # Same character
                gt_formatted.append(d[2])
                pred_formatted.append(d[2])
            elif d[0] == '-':
                # Character only in ground truth (deletion)
                gt_formatted.append(f'\\textcolor{{red}}{{{d[2]}}}')
            elif d[0] == '+':
                # Character only in prediction (insertion)
                pred_formatted.append(f'\\textcolor{{blue}}{{{d[2]}}}')
        
        gt_text = ''.join(gt_formatted)
        pred_text = ''.join(pred_formatted)
        
        # Create visualization
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # Display image
        if len(image.shape) == 2:
            axes[0].imshow(image, cmap='gray')
        else:
            axes[0].imshow(image)
        axes[0].axis('off')
        axes[0].set_title('Input Image')
        
        # Display text comparison
        axes[1].axis('off')
        
        # Create text box
        text_content = f"""
        Ground Truth:
        {ground_truth}
        
        Prediction:
        {prediction}
        
        CER: {TrainingVisualizer._calculate_cer(ground_truth, prediction):.4f}
        """
        
        axes[1].text(0.05, 0.95, text_content, 
                    fontsize=10, family='monospace',
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def create_batch_results_grid(images: List[np.ndarray],
                                 predictions: List[str],
                                 ground_truths: List[str],
                                 max_images: int = 9,
                                 save_path: Optional[str] = None):
        """Create grid of OCR results for a batch"""
        n_images = min(len(images), max_images)
        cols = int(np.ceil(np.sqrt(n_images)))
        rows = int(np.ceil(n_images / cols))
        
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        
        if n_images == 1:
            axes = np.array([axes])
        
        axes = axes.flatten()
        
        for i in range(n_images):
            ax = axes[i]
            
            # Display image
            if len(images[i].shape) == 2:
                ax.imshow(images[i], cmap='gray')
            else:
                ax.imshow(images[i])
            
            # Add title with CER
            cer = TrainingVisualizer._calculate_cer(ground_truths[i], predictions[i])
            ax.set_title(f'CER: {cer:.3f}', fontsize=10)
            
            # Add text annotation
            text = f"GT: {ground_truths[i][:50]}...\nPred: {predictions[i][:50]}..."
            ax.text(0.05, 0.05, text,
                   transform=ax.transAxes,
                   fontsize=8, color='white',
                   bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
            
            ax.axis('off')
        
        # Hide empty subplots
        for i in range(n_images, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle('OCR Results Comparison', fontsize=16, y=0.95)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def _calculate_cer(ground_truth: str, prediction: str) -> float:
        """Calculate Character Error Rate"""
        import editdistance
        
        if not ground_truth:
            return 1.0 if prediction else 0.0
        
        distance = editdistance.eval(ground_truth, prediction)
        return distance / len(ground_truth)

class MetricDashboard:
    """Create comprehensive metric dashboard"""
    
    @staticmethod
    def create_dashboard(metrics: Dict[str, Any],
                        save_path: Optional[str] = None):
        """Create comprehensive metric dashboard"""
        fig = plt.figure(figsize=(16, 12))
        
        # Define grid
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Overall metrics (top-left)
        ax1 = fig.add_subplot(gs[0, 0])
        overall_metrics = {
            'CER': metrics.get('cer', 0),
            'WER': metrics.get('wer', 0),
            'Char Acc': metrics.get('character_accuracy', 0),
            'Word Acc': metrics.get('word_accuracy', 0)
        }
        
        colors = ['lightgreen', 'lightcoral', 'lightblue', 'lightsalmon']
        bars = ax1.bar(range(len(overall_metrics)), 
                      list(overall_metrics.values()),
                      color=colors, edgecolor='black')
        
        ax1.set_xticks(range(len(overall_metrics)))
        ax1.set_xticklabels(list(overall_metrics.keys()))
        ax1.set_ylabel('Value')
        ax1.set_title('Overall Metrics')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, value in zip(bars, overall_metrics.values()):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.4f}', ha='center', va='bottom', fontsize=9)
        
        # 2. Error breakdown (top-middle)
        ax2 = fig.add_subplot(gs[0, 1])
        if 'error_breakdown' in metrics:
            error_types = ['Insertions', 'Deletions', 'Substitutions']
            error_counts = [
                metrics['error_breakdown'].get('insertions', 0),
                metrics['error_breakdown'].get('deletions', 0),
                metrics['error_breakdown'].get('substitutions', 0)
            ]
            
            wedges, texts, autotexts = ax2.pie(error_counts, labels=error_types,
                                              autopct='%1.1f%%',
                                              colors=['lightcoral', 'lightblue', 'lightgreen'])
            ax2.set_title('Error Type Breakdown')
        
        # 3. Character accuracy distribution (top-right)
        ax3 = fig.add_subplot(gs[0, 2])
        if 'character_accuracies' in metrics:
            char_accs = list(metrics['character_accuracies'].values())
            ax3.hist(char_accs, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            ax3.set_xlabel('Character Accuracy')
            ax3.set_ylabel('Frequency')
            ax3.set_title('Character Accuracy Distribution')
            ax3.grid(True, alpha=0.3)
        
        # 4. Training history (middle row, all columns)
        ax4 = fig.add_subplot(gs[1, :])
        if 'training_history' in metrics:
            history = metrics['training_history']
            epochs = range(1, len(history['train_loss']) + 1)
            
            ax4.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
            ax4.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Loss')
            ax4.set_title('Training History')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            # Add second y-axis for accuracy if available
            if 'train_acc' in history:
                ax4b = ax4.twinx()
                ax4b.plot(epochs, history['train_acc'], 'b--', label='Train Acc', linewidth=1.5)
                ax4b.plot(epochs, history['val_acc'], 'r--', label='Val Acc', linewidth=1.5)
                ax4b.set_ylabel('Accuracy')
                ax4b.legend(loc='upper right')
        
        # 5. Confusion matrix preview (bottom-left)
        ax5 = fig.add_subplot(gs[2, 0])
        if 'top_confusions' in metrics and metrics['top_confusions']:
            top_confusions = metrics['top_confusions'][:5]
            confusion_pairs = [c[0] for c in top_confusions]
            confusion_counts = [c[1] for c in top_confusions]
            
            ax5.barh(confusion_pairs, confusion_counts, color='lightblue', edgecolor='black')
            ax5.set_xlabel('Count')
            ax5.set_title('Top 5 Confusions')
            ax5.invert_yaxis()
            ax5.grid(True, alpha=0.3, axis='x')
        
        # 6. Character error rates (bottom-middle)
        ax6 = fig.add_subplot(gs[2, 1])
        if 'character_errors' in metrics:
            char_errors = list(metrics['character_errors'].items())
            char_errors.sort(key=lambda x: x[1], reverse=True)
            top_chars = [c[0] for c in char_errors[:5]]
            top_counts = [c[1] for c in char_errors[:5]]
            
            ax6.barh(top_chars, top_counts, color='salmon', edgecolor='black')
            ax6.set_xlabel('Error Count')
            ax6.set_title('Top 5 Error-Prone Characters')
            ax6.invert_yaxis()
            ax6.grid(True, alpha=0.3, axis='x')
        
        # 7. Model information (bottom-right)
        ax7 = fig.add_subplot(gs[2, 2])
        ax7.axis('off')
        
        if 'model_info' in metrics:
            model_info = metrics['model_info']
            info_text = f"""
            Model: {model_info.get('name', 'N/A')}
            Parameters: {model_info.get('parameters', 0):,}
            Training Time: {model_info.get('training_time', 0):.1f} hrs
            Dataset Size: {model_info.get('dataset_size', 0):,}
            Best Epoch: {model_info.get('best_epoch', 0)}
            Best CER: {model_info.get('best_cer', 0):.4f}
            """
            
            ax7.text(0.05, 0.95, info_text,
                    fontsize=10, family='monospace',
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.7))
        
        plt.suptitle('OCR System Dashboard', fontsize=18, y=0.98)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def export_to_html(metrics: Dict[str, Any], output_path: str):
        """Export dashboard to HTML"""
        import pandas as pd
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>OCR System Dashboard</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                .dashboard {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; }}
                .metric-card {{ background: #f5f5f5; padding: 20px; border-radius: 10px; }}
                .metric-value {{ font-size: 24px; font-weight: bold; color: #2c3e50; }}
                .metric-label {{ font-size: 14px; color: #7f8c8d; }}
                table {{ width: 100%; border-collapse: collapse; }}
                th, td {{ padding: 8px; text-align: left; border-bottom: 1px solid #ddd; }}
                tr:hover {{ background-color: #f5f5f5; }}
            </style>
        </head>
        <body>
            <h1>OCR System Dashboard</h1>
            <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            
            <div class="dashboard">
        """
        
        # Add overall metrics
        overall_html = """
        <div class="metric-card">
            <h2>Overall Metrics</h2>
            <table>
        """
        
        if 'cer' in metrics:
            overall_html += f"""
            <tr>
                <td class="metric-label">Character Error Rate</td>
                <td class="metric-value">{metrics['cer']:.4f}</td>
            </tr>
            """
        
        if 'wer' in metrics:
            overall_html += f"""
            <tr>
                <td class="metric-label">Word Error Rate</td>
                <td class="metric-value">{metrics['wer']:.4f}</td>
            </tr>
            """
        
        overall_html += """
            </table>
        </div>
        """
        
        html_content += overall_html
        
        # Add error breakdown
        if 'error_breakdown' in metrics:
            error_html = """
            <div class="metric-card">
                <h2>Error Breakdown</h2>
                <table>
            """
            
            for error_type, count in metrics['error_breakdown'].items():
                error_html += f"""
                <tr>
                    <td class="metric-label">{error_type.title()}</td>
                    <td class="metric-value">{count}</td>
                </tr>
                """
            
            error_html += """
                </table>
            </div>
            """
            
            html_content += error_html
        
        # Add character statistics
        if 'character_stats' in metrics:
            char_html = """
            <div class="metric-card">
                <h2>Character Statistics</h2>
                <table>
            """
            
            for stat_name, stat_value in metrics['character_stats'].items():
                char_html += f"""
                <tr>
                    <td class="metric-label">{stat_name.replace('_', ' ').title()}</td>
                    <td class="metric-value">{stat_value}</td>
                </tr>
                """
            
            char_html += """
                </table>
            </div>
            """
            
            html_content += char_html
        
        # Add model information
        if 'model_info' in metrics:
            model_html = """
            <div class="metric-card">
                <h2>Model Information</h2>
                <table>
            """
            
            for info_name, info_value in metrics['model_info'].items():
                model_html += f"""
                <tr>
                    <td class="metric-label">{info_name.replace('_', ' ').title()}</td>
                    <td class="metric-value">{info_value}</td>
                </tr>
                """
            
            model_html += """
                </table>
            </div>
            """
            
            html_content += model_html
        
        html_content += """
            </div>
        </body>
        </html>
        """
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        return output_path