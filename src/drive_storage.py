"""Google Drive OAuth2 authentication and unified Drive/Local storage manager."""

from __future__ import annotations

import io
import json
import os
from typing import Optional

from src.config import DEFAULT_DRIVE_FOLDER_NAME, LOCAL_STORAGE_DIR

SCOPES = [
    "https://www.googleapis.com/auth/drive.file",
    "https://www.googleapis.com/auth/drive.readonly",
]

try:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload, MediaIoBaseUpload
    HAS_GOOGLE_LIBS = True
except ImportError:
    HAS_GOOGLE_LIBS = False


def build_client_config_from_keys(client_id: str, client_secret: str) -> dict:
    """Construct an OAuth2 installed-app client config dictionary from Client ID & Secret."""
    return {
        "installed": {
            "client_id": client_id.strip(),
            "client_secret": client_secret.strip(),
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": ["http://localhost"],
        }
    }


def authenticate_with_client_config(client_config: dict):
    """Launch local OAuth2 browser flow and return Google Credentials."""
    if not HAS_GOOGLE_LIBS:
        raise ImportError(
            "Google Drive dependencies are not installed. Run: pip install google-auth google-auth-oauthlib google-api-python-client"
        )
    flow = InstalledAppFlow.from_client_config(client_config, SCOPES)
    creds = flow.run_local_server(port=0, prompt="consent", open_browser=True)
    return creds


def load_local_client_secrets() -> Optional[dict]:
    """Look for `client_secrets.json` or `credentials.json` in the working directory."""
    for candidate in ("client_secrets.json", "credentials.json"):
        if os.path.exists(candidate):
            with open(candidate, "r", encoding="utf-8") as f:
                return json.load(f)
    return None


class StorageManager:
    """Manages reading/writing artifacts and datasets to Google Drive with local fallback."""

    def __init__(
        self,
        creds=None,
        drive_folder_name: str = DEFAULT_DRIVE_FOLDER_NAME,
        local_dir: str = LOCAL_STORAGE_DIR,
    ):
        self.creds = creds
        self.drive_folder_name = drive_folder_name
        self.local_dir = local_dir
        os.makedirs(self.local_dir, exist_ok=True)
        self._service = None
        self._folder_id: Optional[str] = None

    @property
    def is_drive_connected(self) -> bool:
        return bool(HAS_GOOGLE_LIBS and self.creds is not None and self.creds.valid)

    def _get_service(self):
        if not self.is_drive_connected:
            if self.creds and getattr(self.creds, "expired", False) and getattr(self.creds, "refresh_token", None):
                self.creds.refresh(Request())
            else:
                return None
        if self._service is None:
            self._service = build("drive", "v3", credentials=self.creds, cache_discovery=False)
        return self._service

    def get_user_info(self) -> Optional[dict]:
        """Return connected Google account displayName and emailAddress."""
        service = self._get_service()
        if not service:
            return None
        about = service.about().get(fields="user(displayName,emailAddress)").execute()
        return about.get("user")

    def _ensure_drive_folder(self) -> Optional[str]:
        service = self._get_service()
        if not service:
            return None
        if self._folder_id:
            return self._folder_id

        query = (
            f"name = '{self.drive_folder_name}' and "
            "mimeType = 'application/vnd.google-apps.folder' and trashed = false"
        )
        res = service.files().list(q=query, spaces="drive", fields="files(id, name)").execute()
        files = res.get("files", [])
        if files:
            self._folder_id = files[0]["id"]
        else:
            metadata = {
                "name": self.drive_folder_name,
                "mimeType": "application/vnd.google-apps.folder",
            }
            folder = service.files().create(body=metadata, fields="id").execute()
            self._folder_id = folder.get("id")
        return self._folder_id

    def save_bytes(self, filename: str, data: bytes, mime_type: str = "application/octet-stream") -> str:
        """Save bytes locally first, then upload to Google Drive if connected (offline-safe)."""
        local_path = os.path.join(self.local_dir, filename)
        with open(local_path, "wb") as f:
            f.write(data)

        try:
            service = self._get_service()
            if not service:
                return f"Saved locally: {local_path}"

            folder_id = self._ensure_drive_folder()
            query = f"name = '{filename}' and '{folder_id}' in parents and trashed = false"
            existing = service.files().list(q=query, spaces="drive", fields="files(id)").execute().get("files", [])

            media = MediaIoBaseUpload(io.BytesIO(data), mimetype=mime_type, resumable=True)
            if existing:
                file_id = existing[0]["id"]
                service.files().update(fileId=file_id, media_body=media).execute()
            else:
                metadata = {"name": filename, "parents": [folder_id]}
                service.files().create(body=metadata, media_body=media, fields="id").execute()

            return f"Saved to Google Drive ({self.drive_folder_name}/{filename}) & local cache"
        except Exception as exc:
            return f"Saved locally ({local_path}); Drive upload skipped ({exc})"

    def load_bytes(self, filename: str) -> Optional[bytes]:
        """Load file bytes from Google Drive if connected, otherwise from local storage."""
        service = self._get_service()
        if service:
            folder_id = self._ensure_drive_folder()
            query = f"name = '{filename}' and '{folder_id}' in parents and trashed = false"
            files = service.files().list(q=query, spaces="drive", fields="files(id)").execute().get("files", [])
            if files:
                request = service.files().get_media(fileId=files[0]["id"])
                buf = io.BytesIO()
                downloader = MediaIoBaseDownload(buf, request)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
                return buf.getvalue()

        local_path = os.path.join(self.local_dir, filename)
        if os.path.exists(local_path):
            with open(local_path, "rb") as f:
                return f.read()
        return None

    def list_drive_datasets(self, max_results: int = 25) -> list[dict]:
        """List CSV and ZIP files available in the user's Google Drive."""
        service = self._get_service()
        if not service:
            return []
        query = (
            "(name contains '.csv' or name contains '.zip') and trashed = false"
        )
        res = (
            service.files()
            .list(
                q=query,
                pageSize=max_results,
                orderBy="modifiedTime desc",
                fields="files(id, name, size, modifiedTime)",
            )
            .execute()
        )
        return res.get("files", [])

    def download_drive_file(self, file_id: str) -> bytes:
        """Download any file from Google Drive by its file ID."""
        service = self._get_service()
        if not service:
            raise RuntimeError("Google Drive is not connected.")
        request = service.files().get_media(fileId=file_id)
        buf = io.BytesIO()
        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buf.getvalue()
