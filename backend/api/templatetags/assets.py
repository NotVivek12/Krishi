"""Use fresh source assets in development and manifest assets in production."""

import hashlib
from pathlib import Path

from django import template
from django.conf import settings
from django.contrib.staticfiles import finders
from django.templatetags.static import static


register = template.Library()


@register.simple_tag
def versioned_static(path):
    url = static(path)
    if settings.DEBUG:
        source = finders.find(path)
        if source:
            version = hashlib.sha256(Path(source).read_bytes()).hexdigest()[:12]
            separator = "&" if "?" in url else "?"
            url = f"{url}{separator}v={version}"
    return url
