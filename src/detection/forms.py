from pathlib import Path

from django import forms
from django.conf import settings


class FileUploadForm(forms.Form):
    FILE_TYPE_CHOICES = (
        ("image", "Image"),
        ("video", "Video"),
    )

    file = forms.FileField(required=True)
    file_type = forms.ChoiceField(choices=FILE_TYPE_CHOICES, widget=forms.RadioSelect)

    def clean(self):
        cleaned_data = super().clean()
        uploaded_file = cleaned_data.get("file")
        file_type = cleaned_data.get("file_type")

        if not uploaded_file or not file_type:
            return cleaned_data

        extension = Path(uploaded_file.name).suffix.lower()

        valid_image_ext = {".jpg", ".jpeg", ".png"}
        valid_video_ext = {".mp4"}

        if file_type == "image":
            if extension not in valid_image_ext:
                raise forms.ValidationError("Only .jpg, .jpeg, and .png are allowed for images.")
            max_size = settings.MAX_IMAGE_MB * 1024 * 1024
            if uploaded_file.size > max_size:
                raise forms.ValidationError(
                    f"Image exceeds {settings.MAX_IMAGE_MB}MB size limit."
                )
        elif file_type == "video":
            if extension not in valid_video_ext:
                raise forms.ValidationError("Only .mp4 is allowed for videos.")
            max_size = settings.MAX_VIDEO_MB * 1024 * 1024
            if uploaded_file.size > max_size:
                raise forms.ValidationError(
                    f"Video exceeds {settings.MAX_VIDEO_MB}MB size limit."
                )
        else:
            raise forms.ValidationError("Invalid file type selected.")

        return cleaned_data