from django.db import migrations


def drop_retired_nodes(apps, schema_editor):
    from app.workflow.retired_nodes import remove_retired_catalog_nodes

    remove_retired_catalog_nodes()


def restore_retired_nodes(apps, schema_editor):
    """The removed node source is gone, so there is nothing to restore."""


class Migration(migrations.Migration):

    dependencies = [
        ("box", "0008_pythonfile_review_status"),
        ("workflow", "0007_workflow_context_default_and_draft_status"),
    ]

    operations = [
        migrations.RunPython(drop_retired_nodes, restore_retired_nodes),
    ]
