import re


def test_workspace_uses_a_new_script_url_when_script_changes(client, settings, tmp_path):
    settings.DEBUG = True
    settings.STORAGES = {
        "staticfiles": {
            "BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage",
        },
    }
    settings.STATICFILES_DIRS = [tmp_path]
    script = tmp_path / "js" / "app.js"
    script.parent.mkdir()
    script.write_text("console.log('first version');", encoding="utf-8")

    def script_url():
        response = client.get("/")
        assert response.status_code == 200
        return re.search(r'<script src="([^"]+)"', response.content.decode()).group(1)

    first = script_url()
    assert re.fullmatch(r"/static/js/app\.js\?v=[a-f0-9]{12}", first)
    assert script_url() == first

    script.write_text("console.log('updated version');", encoding="utf-8")
    assert script_url() != first
