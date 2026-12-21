try:
    import requests
except ImportError:
    requests = None

import json
from typing import Dict, Any, Optional, List
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DittoClient:
    def __init__(self, base_url: str = "http://localhost:8081", username: str = "ditto", password: str = "ditto"):
        self.base_url = base_url.rstrip('/')
        self.auth = (username, password)
        self.api_version = 2
        self.headers = {
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        }

    def _make_request(self, method: str, endpoint: str, data: Optional[Dict] = None):
        if requests is None:
            raise RuntimeError("The 'requests' package is required for live Eclipse Ditto communication. Install with: pip install requests")
        url = f"{self.base_url}/api/{self.api_version}/{endpoint}"
        try:
            response = requests.request(
                method=method,
                url=url,
                auth=self.auth,
                headers=self.headers,
                json=data,
                timeout=10
            )
            response.raise_for_status()
            return response
        except requests.exceptions.RequestException as e:
            logger.error(f"Request failed: {e}")
            raise

    def create_policy(self, policy_data: Dict[str, Any]) -> Dict[str, Any]:
        policy_id = policy_data.get('policyId')
        if not policy_id:
            raise ValueError("Policy must have a policyId")
        response = self._make_request('PUT', f'policies/{policy_id}', policy_data)
        logger.info(f"Created policy: {policy_id}")
        return response.json() if response.text else {}

    def get_policy(self, policy_id: str) -> Dict[str, Any]:
        response = self._make_request('GET', f'policies/{policy_id}')
        return response.json()

    def delete_policy(self, policy_id: str) -> None:
        self._make_request('DELETE', f'policies/{policy_id}')
        logger.info(f"Deleted policy: {policy_id}")

    def create_thing(self, thing_data: Dict[str, Any]) -> Dict[str, Any]:
        thing_id = thing_data.get('thingId')
        if not thing_id:
            raise ValueError("Thing must have a thingId")
        response = self._make_request('PUT', f'things/{thing_id}', thing_data)
        logger.info(f"Created thing: {thing_id}")
        return response.json() if response.text else {}

    def get_thing(self, thing_id: str) -> Dict[str, Any]:
        response = self._make_request('GET', f'things/{thing_id}')
        return response.json()

    def delete_thing(self, thing_id: str) -> None:
        self._make_request('DELETE', f'things/{thing_id}')
        logger.info(f"Deleted thing: {thing_id}")

    def list_things(self) -> List[Dict[str, Any]]:
        response = self._make_request('GET', 'things')
        return response.json().get('items', [])

    def update_feature(self, thing_id: str, feature_id: str, feature_data: Dict[str, Any]) -> Dict[str, Any]:
        response = self._make_request(
            'PUT',
            f'things/{thing_id}/features/{feature_id}',
            feature_data
        )
        logger.info(f"Updated feature {feature_id} of thing {thing_id}")
        return response.json() if response.text else {}

    def get_feature(self, thing_id: str, feature_id: str) -> Dict[str, Any]:
        response = self._make_request('GET', f'things/{thing_id}/features/{feature_id}')
        return response.json()

    def update_property(self, thing_id: str, feature_id: str, property_path: str, value: Any) -> None:
        response = self._make_request(
            'PUT',
            f'things/{thing_id}/features/{feature_id}/properties/{property_path}',
            value
        )
        logger.info(f"Updated property {property_path} of {thing_id}/{feature_id}")

    def get_property(self, thing_id: str, feature_id: str, property_path: str) -> Any:
        response = self._make_request('GET', f'things/{thing_id}/features/{feature_id}/properties/{property_path}')
        return response.json()

    def update_attributes(self, thing_id: str, attributes: Dict[str, Any]) -> None:
        self._make_request('PUT', f'things/{thing_id}/attributes', attributes)
        logger.info(f"Updated attributes of thing {thing_id}")

    def get_attributes(self, thing_id: str) -> Dict[str, Any]:
        response = self._make_request('GET', f'things/{thing_id}/attributes')
        return response.json()

    def search_things(self, filter_query: str) -> List[Dict[str, Any]]:
        response = self._make_request('GET', f'search/things?filter={filter_query}')
        return response.json().get('items', [])

    def health_check(self) -> bool:
        try:
            response = requests.get(f"{self.base_url}/status/health", timeout=5)
            return response.status_code == 200
        except Exception:
            return False


def load_thing_from_file(filepath: str) -> Dict[str, Any]:
    with open(filepath, 'r') as f:
        return json.load(f)


def save_thing_to_file(thing_data: Dict[str, Any], filepath: str) -> None:
    with open(filepath, 'w') as f:
        json.dump(thing_data, f, indent=2)
