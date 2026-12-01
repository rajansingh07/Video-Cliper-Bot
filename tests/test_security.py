"""Security tests for SSRF protection and path traversal prevention."""
from pathlib import Path
import pytest
from pipeline.validator import SecurityValidator
from storage.local_storage import LocalStorage

def test_allowed_video_urls():
    valid_urls = [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://www.tiktok.com/@user/video/123456789",
        "https://vimeo.com/123456789",
        "https://twitter.com/user/status/123456789",
        "https://x.com/user/status/123456789",
        "https://instagram.com/reel/C123456/",
    ]
    for url in valid_urls:
        is_safe, error = SecurityValidator.validate_url(url)
        assert is_safe, f"URL {url} should be valid, but got: {error}"

def test_ssrf_blocked_urls():
    dangerous_urls = [
        "http://localhost:8000/secret",
        "http://127.0.0.1:8080",
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "file:///etc/passwd",
        "ftp://example.com/video.mp4",
        "http://192.168.1.1/admin",
        "http://10.0.0.1/status",
        "http://172.16.0.1/api",
    ]
    for url in dangerous_urls:
        is_safe, error = SecurityValidator.validate_url(url)
        assert not is_safe, f"Dangerous URL {url} was NOT blocked!"
        assert len(error) > 0

def test_unsupported_domains():
    unsupported = [
        "https://malicious-site.com/exploit.exe",
        "https://example.com/page.html",
    ]
    for url in unsupported:
        is_safe, error = SecurityValidator.validate_url(url)
        assert not is_safe
        assert "Unsupported video source" in error or "Access to" in error

def test_path_traversal_prevention(temp_storage: LocalStorage):
    # Attempting to escape out of storage directory using ../../
    with pytest.raises(ValueError, match="Invalid job ID traversal attempt"):
        temp_storage.get_job_dir("../../etc/cron.d")

    # Safe alphanumeric and dash ids should work
    safe_path = temp_storage.get_job_dir("job-12345-uuid")
    assert safe_path.exists()
    assert str(safe_path).startswith(str(temp_storage.base_dir))

