"""Windows tray controls on the same UI thread as the personal app window."""


def attach_tray(form, icon_path, confirm_exit):
    from System.Drawing import Icon
    from System.Windows.Forms import (
        CloseReason, ContextMenuStrip, FormWindowState, MouseButtons, NotifyIcon,
    )

    icon = Icon(str(icon_path))
    menu = ContextMenuStrip()
    tray = NotifyIcon()
    tray.Icon = icon
    tray.Text = "Research Agent Personal"
    tray.ContextMenuStrip = menu
    exiting = False

    def restore(*_):
        form.Show()
        if form.WindowState == FormWindowState.Minimized:
            form.WindowState = FormWindowState.Normal
        form.Activate()

    def open_from_tray(sender, event):
        if event.Button == MouseButtons.Left:
            restore()

    def exit_from_tray(*_):
        nonlocal exiting
        if confirm_exit():
            exiting = True
            form.Close()

    def closing(sender, event):
        if not exiting and event.CloseReason == CloseReason.UserClosing:
            event.Cancel = True
            form.Hide()

    def closed(*_):
        tray.Visible = False
        tray.Dispose()
        menu.Dispose()
        icon.Dispose()

    menu.Items.Add("앱 열기").Click += restore
    menu.Items.Add("종료").Click += exit_from_tray
    tray.MouseDoubleClick += open_from_tray
    form.FormClosing += closing
    form.FormClosed += closed
    tray.Visible = True
    return tray
