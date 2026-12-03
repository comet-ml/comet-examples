import glob

with open("README.md", "w") as fp:
    for readme_filename in sorted(glob.glob("*/README.md")):
        panel_name, _ = readme_filename.split("/")
        for line in open(readme_filename):
            if line.startswith("####"):
                fp.write(f'\nFor more information, see the panel <a href="https://github.com/comet-ml/comet-examples/blob/master/panels/{panel_name}/README.md">README.md</a>\n')
                break
            text = line.rstrip("\n")
            stripped = text.rstrip()
            if stripped and text.endswith("  "):
                stripped += "  "  # keep Markdown hard line break
            fp.write(stripped + "\n")
        fp.write("\n<hr>\n\n")

    fp.write("""## Upload panels and build dashboards from code

You can also add these panels to your workspace, and attach them to
dashboards, with the Python API in [cometx](https://www.comet.com/docs/v2/api-and-sdk/comet-extensions/overview/)
(version 3.6.8 or later). This is useful when you want the same panels and
dashboards in many projects or workspaces.

The example below uploads the `DataGridViewer` panel code and creates a
dashboard that contains it:

```python
from cometx import API

api = API()

# Upload the panel code to your workspace
with open("DataGridViewer.py") as fp:
    result = api.upload_panel_code("my-workspace", "DataGridViewer", fp.read())
panel_id = result["templateId"]

# Create a dashboard in a project with the panel
dashboard = api.create_dashboard(
    workspace="my-workspace",
    project_name="my-project",
    template_name="Data Grids",
    panels=[panel_id],
)
```

To update the panel later, call `upload_panel_code()` again with
`template_id=panel_id`. The panel is updated in place on all dashboards
that use it. Refresh the browser page to see the change.

You can also use `upload_panel_zip()` to upload a panel zip file,
`update_dashboard()` to rename a dashboard or change its panels, and the
`cometx.views` module to lay out built-in charts, sections, and filters. For
more information, see
[Panels and Dashboards (Python API)](https://www.comet.com/docs/v2/api-and-sdk/comet-extensions/overview/#panels-and-dashboards-python-api).
""")
