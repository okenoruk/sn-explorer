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
    """Manages reading/writing artifacts and datasets to Google Drive with local fallback.

    Outputs are scoped under a dataset-specific subfolder (`dataset_id`, typically the
    uploaded CSV's SHA-256 prefix) so results from different datasets never overwrite
    each other. Reads fall back to `fallback_id` (default `'1'`) when a file does not
    yet exist in the dataset's own folder.
    """

    def __init__(
        self,
        creds=None,
        drive_folder_name: str = DEFAULT_DRIVE_FOLDER_NAME,
        local_dir: str = LOCAL_STORAGE_DIR,
        dataset_id: str = "1",
        fallback_id: Optional[str] = "1",
    ):
        self.creds = creds
        self.drive_folder_name = drive_folder_name
        self.local_dir = local_dir
        self.dataset_id = str(dataset_id).strip() or "1"
        self.fallback_id = str(fallback_id).strip() if fallback_id else None
        os.makedirs(self.active_local_dir, exist_ok=True)
        self._service = None
        self._folder_id: Optional[str] = None
        self._subfolder_ids: dict[str, str] = {}

    @property
    def active_local_dir(self) -> str:
        """Local directory path scoped to the active dataset subfolder."""
        return os.path.join(self.local_dir, self.dataset_id)

    def _fallback_local_dir(self) -> Optional[str]:
        if self.fallback_id and self.fallback_id != self.dataset_id:
            return os.path.join(self.local_dir, self.fallback_id)
        return None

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

    def _ensure_drive_subfolder(self, subfolder_name: str, create: bool = True) -> Optional[str]:
        service = self._get_service()
        if not service:
            return None
        if subfolder_name in self._subfolder_ids:
            return self._subfolder_ids[subfolder_name]

        parent_id = self._ensure_drive_folder()
        if not parent_id:
            return None

        # Support nested paths such as "<dataset_hash>/<YYYYMMDD_YYYYMMDD>"
        segments = [seg for seg in str(subfolder_name).replace("\\", "/").split("/") if seg]
        current_path = ""
        for seg in segments:
            current_path = f"{current_path}/{seg}" if current_path else seg
            if current_path in self._subfolder_ids:
                parent_id = self._subfolder_ids[current_path]
                continue

            query = (
                f"name = '{seg}' and '{parent_id}' in parents and "
                "mimeType = 'application/vnd.google-apps.folder' and trashed = false"
            )
            files = service.files().list(q=query, spaces="drive", fields="files(id, name)").execute().get("files", [])
            if files:
                parent_id = files[0]["id"]
            else:
                if not create:
                    return None
                metadata = {
                    "name": seg,
                    "parents": [parent_id],
                    "mimeType": "application/vnd.google-apps.folder",
                }
                folder = service.files().create(body=metadata, fields="id").execute()
                parent_id = folder.get("id")
            self._subfolder_ids[current_path] = parent_id

        self._subfolder_ids[subfolder_name] = parent_id
        return parent_id

    def save_bytes(self, filename: str, data: bytes, mime_type: str = "application/octet-stream") -> str:
        """Save bytes into the dataset subfolder locally first, then Google Drive if connected."""
        os.makedirs(self.active_local_dir, exist_ok=True)
        local_path = os.path.join(self.active_local_dir, filename)
        with open(local_path, "wb") as f:
            f.write(data)

        try:
            service = self._get_service()
            if not service:
                return f"Saved locally: {local_path}"

            folder_id = self._ensure_drive_subfolder(self.dataset_id, create=True)
            query = f"name = '{filename}' and '{folder_id}' in parents and trashed = false"
            existing = service.files().list(q=query, spaces="drive", fields="files(id)").execute().get("files", [])

            media = MediaIoBaseUpload(io.BytesIO(data), mimetype=mime_type, resumable=True)
            if existing:
                file_id = existing[0]["id"]
                service.files().update(fileId=file_id, media_body=media).execute()
            else:
                metadata = {"name": filename, "parents": [folder_id]}
                service.files().create(body=metadata, media_body=media, fields="id").execute()

            return f"Saved to Google Drive ({self.drive_folder_name}/{self.dataset_id}/{filename}) & local cache"
        except Exception as exc:
            return f"Saved locally ({local_path}); Drive upload skipped ({exc})"

    def _load_drive_from_folder(self, folder_id: Optional[str], filename: str) -> Optional[bytes]:
        if not folder_id:
            return None
        service = self._get_service()
        if not service:
            return None
        query = f"name = '{filename}' and '{folder_id}' in parents and trashed = false"
        files = service.files().list(q=query, spaces="drive", fields="files(id)").execute().get("files", [])
        if not files:
            return None
        request = service.files().get_media(fileId=files[0]["id"])
        buf = io.BytesIO()
        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buf.getvalue()

    def load_bytes(self, filename: str, use_fallback: bool = True) -> Optional[bytes]:
        """Load file bytes from the active dataset subfolder, falling back to `fallback_id` (`1`)."""
        folder_ids_to_check = [self.dataset_id]
        if use_fallback and self.fallback_id and self.fallback_id != self.dataset_id:
            folder_ids_to_check.append(self.fallback_id)

        # Try Google Drive first if connected
        try:
            service = self._get_service()
            if service:
                for fid_name in folder_ids_to_check:
                    fid = self._ensure_drive_subfolder(fid_name, create=False)
                    content = self._load_drive_from_folder(fid, filename)
                    if content is not None:
                        return content
        except Exception:
            pass

        # Local active subfolder, then fallback subfolder (`storage/1`)
        for fid_name in folder_ids_to_check:
            local_path = os.path.join(self.local_dir, fid_name, filename)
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
