from fastapi.testclient import TestClient
from neural_search.api.app_main import app


def test_session_csrf_and_source_containment():
    with TestClient(app) as client:
        assert client.get('/app/state').status_code == 403
        session = client.get('/app/session')
        assert session.status_code == 200
        assert session.headers['set-cookie'].find('HttpOnly') >= 0
        assert client.post('/app/search', json={'query': 'alpha'}).status_code == 403
        headers = {'X-CSRF-Token': session.json()['csrf_token']}
        assert client.post('/app/search', json={'query': ' '}, headers=headers).status_code == 422
        assert client.get('/app/documents/../../etc/passwd/source').status_code == 404
        assert client.get('/app/documents/unknown/source').status_code == 404
        assert session.headers['cache-control'] == 'no-store'
        assert 'access-control-allow-origin' not in session.headers


def test_unexpected_host_is_rejected():
    with TestClient(app) as client:
        assert client.get('/app/session', headers={'Host': 'example.com'}).status_code == 400
