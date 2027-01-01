# NInfer-all Desktop

The desktop launcher controls one local `ninfer-serve` process. The
[desktop source](https://github.com/iamwavecut/ninfer-all/tree/master/desktop)
builds separately from the inference engine. The launcher includes its interface,
fonts, option descriptions and model catalog. You can edit profiles offline.
The server package, model files and GPU driver are separate.

## Install the launcher

Open the [Desktop releases](https://github.com/iamwavecut/ninfer-all/releases?q=desktop-).
Select the newest release with a tag that starts with `desktop-`.
The default GitHub download points to the server.

| System | x64 | ARM64 |
|---|---|---|
| Windows | `windows-x64.zip` | `windows-arm64.zip` |
| Debian 13 | `amd64.deb` | `arm64.deb` |
| Linux portable | `linux-x64.tar.gz` | `linux-arm64.tar.gz` |
| macOS 26 or later | `macos-x64.zip` | `macos-arm64.zip` |

Each file starts with `NInfer-all-<version>-`. Extract the entire archive
or install the Debian package. On Windows, open `ninfer-desktop.exe`.
On Linux, run `ninfer-desktop`. On macOS, move `NInfer-all.app` to
Applications. The macOS application has an ad hoc signature and no Apple
notarization. The publisher signature on the download is separate from
the operating system's trust checks.

The published CUDA server packages require Windows x64 or Linux x64 and a
compatible NVIDIA GPU. You can use the launcher on the other targets to
edit profiles, browse the catalog and inspect settings.

## Build the application

Use CMake 3.25 or later, Git, a C++20 toolchain, Python 3.11 or later and
stable Rust with Cargo. The first build fetches pinned source dependencies.
The executable uses the system window manager. It does not need a browser,
Python, Rust or the CUDA Toolkit on the user's computer.

On Debian 13, install the development packages for D-Bus, IBus, X11, Wayland and Vulkan.
For example, with the compiler and Rust toolchain already available, run the following
commands from the repository root.

```bash
sudo apt install ninja-build pkg-config libdbus-1-dev libvulkan-dev libwayland-dev \
  wayland-protocols libxkbcommon-dev libegl-dev libdecor-0-dev libx11-dev \
  libxext-dev libxrandr-dev libxfixes-dev libxi-dev libxss-dev libxcursor-dev \
  libxtst-dev libfontconfig1-dev libibus-1.0-dev
cmake -S desktop -B build/desktop -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/desktop -j
ctest --test-dir build/desktop --output-on-failure
cmake --install build/desktop --prefix build/desktop-dist
build/desktop-dist/ninfer-desktop
```

On Windows x64 or ARM64, run the same CMake and CTest commands in a developer shell
with Ninja, the Windows SDK and a matching Rust target. Start
`build\desktop-dist\ninfer-desktop.exe`. The Windows build links the compiler
runtime statically. Distribute the `licenses` directory with the executable.

To package the Debian 13 amd64 or arm64 build, install `librsvg2-bin` on the build host.
Run `sh desktop/package-debian.sh build/desktop-dist build/ninfer-desktop.deb`.
The package adds an application menu entry in the `Utility` category.
In Xfce, select **Applications → Accessories → NInfer-all**.
The package includes PNG icons for desktops that cannot display the SVG logo.
It puts the project license and third-party notices in
`/usr/share/doc/ninfer-desktop/copyright`.
It uses the system C and C++ libraries, D-Bus
and the Wayland client library. It does not require FUSE. The notification area
requires a desktop with indicator support. On Debian, install
`libayatana-appindicator3-1` for the native tray menu. The desktop must
provide a StatusNotifier host or an X11 system tray.

If the system tray is unavailable, the launcher opens the window even if
you selected a hidden start. If the tray disappears while the window is
hidden, the launcher shows the window at the next desktop check. Your
preferences stay intact and the server continues to run.

The launcher tries to register the icon again when the panel returns.
If the panel refuses the icon, the launcher tries again after 3 seconds.
Further attempts are at least 30 seconds apart. When the icon returns,
the window stays open. Use **Show window** in the tray menu to restore
a window you hid.

## Choose a file or directory

The launcher uses the system file picker. On a minimal Linux desktop, the
file picker can be unavailable. If it cannot open, enter or paste the full
path in the launcher. For a profile export, include the file name. Confirm
before you replace an existing file. If you cancel a system picker, the
launcher keeps the current selection.

## Start a server

1. Open **Updates**. Select the directory that contains `ninfer-serve`, or
   select **Check for updates** and choose a directory for the portable package.
   Check the version, platform and total archive size. Select **Install server**
   to review the destination. Use an empty directory or enter a new path.
   Keep your models outside it. The launcher checks the disk that contains
   the parent directory without creating the new path.

   **To download** excludes saved bytes. **Space needed** includes the
   remaining download and a reserve of twice the archive size for assembly
   and extraction. **Available** shows the free space on the selected disk.
   The estimate cannot guarantee that the unpacked files will fit. Select
   **Download and install** to continue, or **Install server** if all parts
   are already on disk. The launcher checks each part before use. You can
   cancel the dialog and set up profiles without a server.
2. Open **Select model** in **Server setup**. Choose an installed model
   by name. To get a new one, open **Model catalog**, select **Download model**
   and confirm the size and destination. Select **Select model** when the files
   are ready. For a model outside the catalog, use **Select file** or **Enter path**.
3. Choose **Basic** for common settings or **Expert** to search the
   [startup flags](https://iamwavecut.github.io/ninfer-all/docs/server-options.html).
   Search by the setting name in the selected language, English or Russian.
   You can also enter a flag such as `--stats-port` or `--no-cuda-graph`.
   Select an option label to edit its value. Use Shift+Enter between repeated
   arguments. Reset an option to omit it from the command line. An explicit
   value can match the default and still override a configuration file.
4. Save the profile. Start the server and open **Diagnostics** for the log,
   client URLs, request slots and GPU readings when available.
   The launcher polls the child over HTTP once per second. A dash means that
   there is no sample.
5. The window close action offers to stop the server or keep it in the tray
   when a tray is available. The launcher requests a graceful stop before
   replacing a running server or a checkpoint it uses.
6. You can download and check a server archive while the server runs.
   The launcher waits for the server to exit before unpacking the archive.
   Cancel the stop prompt to postpone the change. Open **Updates** to apply
   or discard the staged files before you quit. When you apply the change,
   check the current profile, client address and active requests in the prompt.
   A restart uses the profile from the running process, including its unsaved
   options. Edits you made after startup stay in the editor.

### Check a server folder

The launcher opens the window while it checks the saved server version.
You can edit your draft during the check. Wait for the result before you
start the server, run a memory check or change the installation.

To select an existing installation, open **Settings** and select
**Use existing folder**. The launcher checks the selected folder in the
background. If you type a path, you can cancel or change it during the
check. If the check fails, the previous folder stays in use.

### While a process starts

The launcher creates the server, memory check or calibration process in the
background. You can continue to edit the draft. The command keeps the
settings you selected at startup. **Diagnostics → Monitor** shows the
server process ID when the operating system returns it.

Select **Cancel start** to cancel a pending launch. If the operating system
already started the process, the launcher requests a stop and waits for it
to exit. During this time, you cannot start a second process. If you choose
to exit the launcher, it also waits for this cancellation.

When you confirm a manual restart, the launcher waits for the old process
to exit in the background. The next process uses the settings you confirmed.
Changes you make during the wait stay in the draft.
If the operating system rejects a manual restart, the launcher tries to
start the previous profile again.

### Move the server to another disk

In **Settings**, check **Server folder** before you move the server.
An ellipsis in a long path hides the middle of the path.
Select **Copy path** to copy the full path of the current server folder.

1. Open **Settings**. Select **Move server**.
2. Select an empty folder outside the current server folder. You can also enter a new path.
3. Compare **Space needed** with **Available**. The estimate includes the files in the server package.
   The file system can require more space for directories and allocation.
4. Select **Prepare move**. The launcher checks the files against `SHA256SUMS.txt` and verifies the copy.
   A running server continues to serve requests. You can cancel the copy or verification in **Updates**.
5. Check the source, destination and current requests in the confirmation dialog.
   Select **Stop, move and restart** for a running server. For a stopped server, select **Move server**.

To postpone the move, cancel the confirmation dialog. In **Updates**, select **Move server** to continue
or **Discard move** to remove the copy. The launcher also removes the staged copy when you quit.

The launcher restarts the server with its original settings. It keeps later edits in the draft.
After a successful restart, the launcher checks the original files again before it removes them.
If you moved a stopped server, it stays stopped.

### Estimate memory before a start

1. Stop the server. Select one model and set its options in either view of
   the launch form. Routers, `--copies` and action models do not support this check.
2. Select **Estimate memory** below the model. The [memory plan](memory.md#memory-plan)
   temporarily uses the actual GPUs and can also use pinned RAM. It opens no port.
   You can stop the estimate from the bottom bar.
3. Read the estimated VRAM for all GPU buffers, the KV cache size and its token
   capacity. The buffers already include device KV. Do not add the two sizes.
   Select the result to see each GPU and the log in **Diagnostics**.
4. If you change a setting, repeat the estimate. The launcher runs the check
   on demand with a copy of the draft and `--log-level info`. It keeps your
   profile, log level and launch mode. Select **Start server** when you are ready.

A successful check means the configuration fit when the process ran. Available memory can change.
If the server reports only rounded device sizes, the launcher can approximate the total
from a complete set of rows without a host KV tier. It shows the token count separately.
It never uses the entire state allocation as the KV size. A dash or **Not reported**
means the server did not give enough information.

In **Diagnostics**, select **Server output** or **Error details** to inspect the log.
**Copy report** copies the last 64 KiB with the configured API key and admin token masked.

You can also select **Estimate only** for `--memory-plan` in **Expert**.
The bottom button then opens the report directly and uses your selected log level.
If the log hides the sizes, set `--log-level info` and repeat the check.
Select **Use server mode** to clear the option in the draft.
For an inherited option, use **Configuration files** to find its source.
Remove the flag from that file or remove the file from the draft.

### Check settings for a model

When you select a local model, the launcher reads its v3 or v4 directory
in the background. It also reads the directory of a separate drafter.
It does not load weights or use the GPU for these checks.

- Select the message below the model to open the affected setting. For a
  value from a configuration file, select the message to inspect the file
  order. The launcher keeps the value until you change it.
- A warning triangle indicates a conflict. For example, choose a request
  count instead of **Auto** if the selected model requires a number. The
  launcher checks the new profile again before it asks to stop a running
  server for a manual restart.
- An information icon indicates an advisory. You can still start the server.
  The native context is the training window. Available GPU memory and
  scaling settings can change the usable limit. A model can also reduce a
  prefill chunk to a smaller size.

The available draft methods depend on the architecture and components
in the file. The draft width can also depend on a separate DSpine file.
Matching the vocabulary size, hidden size and layer count cannot prove
that a drafter was trained for that checkpoint.

The launcher uses the rules from its own build. It leaves unknown formats,
unreadable directories and directories larger than 64 MiB to the server.
A file name or catalog label does not determine the limits. The installed
server checks the complete model, device and configuration at startup.

### If an installation fails

- If the disk fills up while the launcher unpacks the server, free space on
  the destination disk. Start the download again. For other extraction
  errors, also check write access to the destination. If the server was
  running, the launcher tries to start the previous version with its
  original settings.
- If the downloaded package has missing or unexpected files, check for
  updates and download it again. If the **installed** files do not match
  `SHA256SUMS.txt`, keep your files and choose a different empty folder.
  The launcher checks the contents before it replaces or removes a package.
- If the launcher cannot start `ninfer-serve` or `ninfer-calibrate`, check
  that the program is present and that your account can run it.

### Check the server address and ports

Set **Server address** to an IP address or host name without a protocol or port.
Use `127.0.0.1` for local access. Enter IPv6 addresses without brackets.
For all IPv4 interfaces, use `0.0.0.0`. The API port and a separate metrics
port must differ. Set `--stats-port` to `0` to serve metrics on the API port.

Before launch, the application checks the listen address and ports, including
settings from configuration files. If a port is busy, the editor shows the
port number. Change the setting and apply it, or cancel and free the port.
Then start the server again. Edits apply to the profile. They leave the
configuration files intact.

Before a manual restart, the application checks new addresses and ports while
the server still runs. It checks all ports again after the server stops.
A check does not reserve a port. If another process takes it during startup,
check the server log.

### Check options against the server package

The launcher reads `help/ninfer-serve.txt` from the selected portable server.
It does not start a second server or send your profile over the network.

- In **Expert**, open **In this version** to see arguments that the server
  lists and this launcher does not know. The group appears only when there
  are such arguments. Use the command name to open the original help.
- You can set a flag, select a listed mode, or enter a number for `N`, `F`,
  `N|auto` or `auto|N`. Reset the setting to omit the argument. The server
  checks its limits and supplies its default. For switches, the launcher
  offers both states if the help lists both forms or declares support for
  the `--no-` prefix. For other forms, such as a path or two values,
  update the launcher to edit the argument.
- The launcher also compares explicit lists of modes for known options.
  This includes options that accept a number or a mode such as `N|auto`.
  The menu shows the modes in the selected package, subject to model limits.
  When those lists differ, the option help shows the installed syntax
  above the built-in description. New modes keep their command-line names.
  If the server no longer lists a saved mode, enter a different value
  or reset the option. Reset lets the server choose its default.
  If the server requires a different type of value, the old editor is
  unavailable. Reset the option or select a compatible package.
  Search by name to find an option that the package no longer lists.
- If the package omits a configured option or mode, select the message below
  the model to review it. This includes values from launch files. Before
  launch or restart, check the affected options in the confirmation window.
  Cancel to edit them. If you continue, the server can reject the command.
  A warning does not remove a value.
  If you switch back to a package without a launcher extension, reset the
  unknown argument in **Changes** or select the package that supports it.
  The launcher keeps the saved profile.

Some accepted settings do not appear in the help. A matching name does not
guarantee identical defaults, limits or behavior. If the launcher cannot
recognize the packaged help, it uses its built-in list.

## Profiles

Select the profile name above the launch settings or the catalog. Type part
of a profile name, a model name or a file path. Press Enter to open the
first match, or use Up and Down to select a different row. When the search
field is empty, Home and End select the first and last rows. Escape clears
the search. Press Escape again to close the list.

Select **New profile** to start with an empty configuration. If you have
unsaved changes when you create or switch profiles, you can save the
current profile, discard the changes or cancel. A running server keeps
its launch settings until you restart it.

When you quit, the launcher keeps one draft for the active profile in
`settings.json`. The next time you open the launcher, **Draft restored**
appears. Select **Unsaved changes** to compare the draft with the saved
profile. The draft includes the selected model, working directory, linked
files and applied options. It excludes text in an open editor, undo history
and session key values. Enter the keys again before you start the server.

Select **Revert all edits** to return to the saved profile. To remove
overrides, use **Reset all settings**. If you switch profiles and discard
your edits, the launcher removes the draft. If the launcher cannot write
the draft on exit, select **Cancel** to keep working and check file access.

Select **Save profile** or press Ctrl+S to save the current settings.
Use the arrow next to **Save profile** to save a copy, import an INI or
JSON launch configuration, or export INI. A copy includes the current
edits and leaves the original profile as it was on disk.

Before you import a profile, review **What will change**. The comparison
includes options from linked configuration files, profile overrides and
the working directory. It resolves relative paths. **File settings**
shows the imported settings with their original paths and repeated
arguments in launch order. If the launcher cannot compare the settings,
it shows the file settings with a warning.

Select **Replace draft** to use the imported settings. If the draft, a
linked file or the imported settings change during review, check the
updated list and confirm again.
Import replaces the draft and removes its file links. It leaves the
source files and the running server alone. Keys from the imported file
apply to the current session. The preview hides their values. Select
**Save profile** to keep the new settings.

If the launcher rejects a value during import, your draft stays intact.
The error message shows the option name, the limits for the imported
settings and the translated modes with their file syntax. Select
**Documentation** to open the guide for that option. The guide shows
defaults and sources for your current draft.

For a configuration file error, check the file path. If the server
parser reports an error, select **Original error message** to read its
diagnostic in English. A JSON syntax error omits the input text.

### Review changes

Select **Saved** or **Unsaved changes** under the page title to compare
**Saved** and **Draft** side by side. The count includes the model, working
directory, added or removed options and the order of related arguments. Select an option
name for help. Select **Revert** to restore one row or **Revert all edits**
to restore the whole saved profile after confirmation. The running server
keeps its settings. The comparison hides session keys. If you remove a key
and restore its prompt, enter the key again before launch.

**Changes** also lists **Overrides** and **Non-default** settings. An
explicit value counts as an override even when it matches the inherited
value. Equivalent numbers such as `0.90` and `0.9` compare equal. The
order of devices and adapters matters. **Reset all settings** removes
the overrides and keeps the selected model and working directory.

### Reset settings

Use **Reset** on one row to remove its override. In the basic view,
**Reset section** lists only the overrides in the displayed group.
In the expert view, search results are grouped by section. **Reset section**
lists all overrides in that section. **Outside search** identifies entries
that did not match your search. The frequent settings list has individual
reset buttons only.

Review the list and the count on the **Reset** button. Press Esc to
cancel. **Reset all settings** also detaches configuration files and
removes session key prompts. The files stay on disk. A model supplied
only by a detached file no longer applies. Resetting the draft does not
change a running server.

Select **Undo reset** in the sidebar or press Ctrl+Z (Command+Z on macOS)
outside an editor to restore the previous draft, including unsaved edits.
This restores the last reset until you edit, save, replace or switch the
profile. If the reset removed a session key, enter it again before launch.

### Configuration files

Select the arrow next to **Save profile**, then **Configuration files**.
Select **Add file** for each INI or flat JSON file. Select a row to move
that file up or down, copy its path or remove it from this profile. These
actions leave the original files intact.

The first file sets the working directory if the profile has none. When
you import a file that has relative paths, the launcher uses that file's
directory. Use **Change folder** to set a different working directory.
For example, select the repository root for the files in `configs/`.
The server uses one working directory for all relative paths in the
profile and its files. Save the profile to keep this choice.

The launcher uses the server option parser from its own build. It reads
the files in order, then applies the profile. A later list replaces the
entire earlier list, including related spellings such as `--lora` and
`--lora-scaled`. **Launch settings** shows the resulting arguments and
their sources. Reset a profile option to restore the value from the files.
**Changes** compares overrides with the file values when the files form
a valid configuration by themselves. The installed server checks the
actual model and hardware at startup.

Select **Copy settings into profile** to replace the links with an editable
copy. Enter the keys from the files again before launch. Export writes
one INI file with the combined settings and absolute local paths from the
working directory. Use a separate destination. INI cannot represent a
multiline value or the literal strings `true` and `false` for text options.

### Session keys

The launcher saves the names of required
session options in the profile. It omits the values of `--api-key` and
`--admin-token`. When you load that profile, select **Enter key** or
**Enter token** and apply each value. Then start the server. If another
profile is running, the launcher asks for the missing values before it
offers to stop that process. Cancel keeps the current server running.

To stop using a session option, open its field and select **Remove from
profile**. Save the profile to keep this change. INI exports omit both the
values and the reminders. If you import an INI export or load a profile
saved before the reminders were available, set the required keys again.

The key fields hide the text and disable input methods that can show it
in a separate window. Type the key directly or paste it. Use paste for
characters that require composition. You cannot copy or cut a key, or
recover an earlier key with Undo.
The launcher masks the values in the command preview and server output.
A process inspector can still see the child arguments. A configuration
file that you supply with `--config` can contain its own keys. The launcher
leaves that file in place.

## Edit text

Click to place the cursor. Drag to select text or double-click to select
a word. In a long path, use Home and End to see the beginning and the end.
Left and Right move by one character. Hold Ctrl to move by word or Shift
to extend the selection. Backspace removes the character before the cursor.
Delete removes the next character.

Use Ctrl+A to select all, Ctrl+C to copy, Ctrl+X to cut and Ctrl+V to paste.
Ctrl+Z undoes an edit and Ctrl+Y restores it. Closing the field clears its
history. For options that accept more than one value, press Shift+Enter
between values. The field shows each line break as a semicolon.

If you use an input method, the launcher underlines the text you are
composing. Confirm the text to include it in the value or profile search.
Escape cancels the composition and keeps the field open.
Use Tab and Shift+Tab to move between the field and the buttons.

## Window and preferences

Open **Settings** to choose a language, theme or neutral accent. The system
language and theme are the defaults. The launcher tries the preferred
languages in order and falls back to English. For Traditional Chinese, it
tries the next language. You can select Simplified Chinese manually.

The launcher saves your selection. A language change keeps your regional
settings. **Settings** shows a sample number and a short date. The same
formats apply to counts, file sizes, numeric options and catalog dates.

The status bar and the monitor use the same percent format as download
progress. The elapsed time uses the local time separators. The hours
continue past 24. When the number and date regions match, **Settings**
also shows a sample percentage and duration. Changing the interface
language leaves the regional formats in effect.

You can enter a whole number without grouping or paste it with the digit
groups in your regional settings. For a decimal value, use the regional
decimal separator or a period. A period in a decimal field always means
a decimal point unless you also include the regional decimal separator.
For example, with German formats, enter `0,75` or `0.75` for `--top-p`.
The launcher keeps the number format that was active when you opened the
field. Correct a number outside the displayed limits before you apply it.
The limits can depend on other options, such as the active draft method.
If a setting accepts a number or a named mode, the editor shows the
numeric range next to the default or below it. Select a mode with the
buttons below the input field. For example, for `--prefill-tail`, you can
select `exact` or `full`, or enter a row count. A row count changes the
output of DeepSeek-V4.1.

In **Expert**, open the value menu to see the choices. A check mark
identifies the current choice. The menu shows the server token beside its
translated name. For example, select **System RAM** to set
`--expert-residency host`. Select **Reset** to remove a profile override.

Long menus open with the current choice in view. This includes installed
models, GPU devices, network interfaces and modes from the server package.
Scroll with the wheel or touchpad, drag the scroll bar or click its track.
The form behind the menu stays in place. Use the arrow keys to move one row.
Use Page Up and Page Down to move through a longer list.
Home and End move to the first and last choices.
Press Enter to select a choice or Escape to cancel.

Select the switch or its name to change a setting with a known on or off
value. If the default depends on the environment, neither button is
selected until you specify a value. For example, the server decides
whether to use log colours based on the output device. **Reset** returns
that decision to the server or the configuration file. **Auto** appears
only if the server accepts it as an explicit value.

Use Tab to move to a switch or a group of buttons. Press Space to select
the focused value. In a group, use the arrow keys to select another value.

For a setting that accepts both numbers and named modes, select the
value field or the parameter name to enter a number. The field starts
empty for a named mode. To discard an override, use **Reset**. Select
the arrow to see presets and other modes, such as **All tokens** for
`--kv-resident`.

Select the flag below the parameter name to read about the setting without
changing it. This also works for a switch or an unavailable setting.
The first paragraph explains the setting in your interface language.
Below the summary, check the server default and the available numeric
range. For settings that also accept named modes, each translated
mode includes its spelling in a configuration file. A separate row shows
values from the configuration file and the active profile. **In draft**
identifies an override that differs from the saved profile.
For example, the default port is 8080. If the file sets 9001
and the profile sets 9101, clients connect to port 9101. Reset the profile
option to use 9001. **Pinned** identifies an explicit value that matches
the value after a reset. For secrets, paths and free text, the row shows
only the source.

Every option has a summary and a guide in all eight interface languages.
Related settings share a guide that explains how they interact.
For **GPU profile**, compare the four modes here or in **Diagnostics**.
Select **Original in English** to read the full server reference.
Select **Back to option details** to return to the translated guide.
If the interface language changes, the open guide uses the new language.
The editor also updates the labels and keeps the text that you entered.
All of this information is available offline.
In the editor, select **Documentation** to open the same page.
Press Escape to return to your field without losing your edit.

The default can depend on the model, adapter, or request count. For
example, with 32 concurrent requests the default queue holds 32 requests.
If the server determines the value at startup, the editor shows the
source of the default and leaves the input empty. An explicit value that
matches a known default stays in the profile until you reset it.

Profiles, INI exports and server arguments use ungrouped digits and a
decimal point. Use server syntax for ports, device IDs, lists, paths
and compound options such as `--post-thinking-sampler`.

To change sampling after reasoning, open `--post-thinking-sampler`.
Select a field, then enter its value. For example, `temp=0.7,top_k=20`
sets the temperature and the number of candidate tokens.
The plus sign adds a field. A check mark identifies a field with a valid value.
Select that field to replace its value. If a field appears more than once,
the last value applies. Select a warning to correct the first invalid value.
An explicit zero stays in the profile. Reset removes the entire option.

An INI file can also set individual fields such as \`--post-thinking-top-k\`.
The launcher keeps their order on import. When several options control answer
sampling, **Apply last** puts all occurrences of the edited option after
the other options. For example, if the file sets Top K to 20, use **Apply
last** with \`top_k=30\` to select 30.

Use commas between entries in these lists.

- For `--stage-layers`, enter a positive layer count for each GPU in pipeline order.
- For `--tensor-split`, enter a positive share for each GPU in `--devices` order.
  Only DeepSeek-V4.1 allows a zero share on the first GPU.
- For `--batch-draft-tokens`, enter limits from 0 to 15 for batches of two, three or more requests.
  The last limit also applies to larger batches.

On Windows the launcher uses the current user's regional settings. On Linux
it reads the session language preferences and uses the installed locales
for numbers, dates and time. You can set `LC_NUMERIC` and `LC_TIME` separately.
`LC_ALL` overrides both. If you see two regions, the first is for numbers
and the second is for dates. A missing locale uses ungrouped numbers or
ISO dates. On Linux the launcher selects percent spacing and order from
the numeric locale. It uses a percent sign after the digits for an unknown
locale. Restart the launcher after changing the session environment.

Use **Restore system appearance** to follow the system theme and accent again.
The launcher updates the window and open confirmations when the system
appearance changes. It keeps your draft and the running server. On Linux,
the desktop settings portal supplies the theme, accent, contrast and motion
preferences. The available settings depend on your desktop. Without a system
accent, the launcher uses a neutral colour. The launcher adjusts low-contrast
colours so that you can read the labels.

If the desktop gets smaller, the launcher reduces an oversized window.
If the same display has enough space again, the launcher restores the
previous size. A manual resize or a move to another display cancels this
restore. On Wayland, the compositor controls the window position. If part
of a floating window stays outside the display, use the desktop's move
command to bring the window into view.

Windows contrast themes use the system colours for text, buttons and
selections. While a contrast theme is active, it takes precedence over
your appearance preferences. When you turn it off, your preferences apply
again.
Press Escape to close a menu or return from Settings to the previous view.

The launcher includes the Chinese and Japanese characters in its translations
and the language menu. The fonts also cover common Han characters and kana
for profile names and paths. Other characters in file names and server
output can require system fonts. You can change the language while the
window is open.

When you add a server option, add its name to `desktop/option_names.json`.
Use the order Russian, English, German, Spanish, French, Portuguese,
Simplified Chinese and Japanese. To reuse an existing interface label,
enter its Russian key from `desktop/labels.json` in place of the array.
Use the same order in `desktop/option_values.json` for named choices,
default descriptions, short editor hints and detailed explanations.
In `details`, separate option names with spaces to share one guide.
Each option must occur exactly once. The generator checks the set of options
and all eight translations. In `desktop/resources.py`,
keep literal values separate from descriptions. The resource generator
checks the names, named choices, default values and hints at build time.
Supply a short explanation for each option in all eight languages. Include
the most important condition or effect on the answer. The launcher test
checks that the explanation fits on two lines in the editor.
The test `ninfer_desktop_resources_test` runs the generator with the other host tests.

If you change a translation, use Python 3.11 with `fonttools==4.69.1` to run
`python3.11 desktop/fonts/subset.py`. If it reports missing characters, follow
the source and checksum instructions in
[subset.py](https://github.com/iamwavecut/ninfer-all/blob/master/desktop/fonts/subset.py).
Run the script again with the directory of the two source fonts as its
argument. Include the updated subsets with the translations. Ordinary builds
use the checked-in subsets and do not require fonttools.

The launcher uses the system display scale when the window can show the
full form. If the work area is too small, the launcher opens maximized and
reduces the scale to keep all controls accessible. On Windows, confirmation
dialogs use the system controls. Press Escape to cancel.

On Linux, the launcher uses its own fonts for confirmation and error messages
in a separate window. Press Escape to cancel. Enter selects Cancel until
you move the selection with Tab or the arrow keys. Use the mouse wheel,
Page Up or Page Down to read a long message. Press Ctrl+C to copy the text.
A warning about active requests stays visible when you scroll.

**About** shows the launcher version and the state of the local server.
Click a version to select the full number, or drag across the digits you need.
With the keyboard, press Tab to reach a version and Enter to select it.
Hold Shift and press an arrow key, Home or End to adjust the selection.
Press Ctrl+C to copy, Ctrl+A to select the full number or Escape to clear
the selection. Open **License** to read the bundled Apache license offline.
The project and contact links open in your default browser.

## Catalog order

**Newest first** uses the first date each model variant appeared in the
project's published model lists. A new checksum for the same key keeps
the original date. This date can differ from the upstream model release.
The launcher uses the system date order.

Select **By family** to group related models. The family with the newest
matching release comes first. Select a heading to collapse that family.
Search includes family names and reveals matches in collapsed groups.
**By name** sorts all matching variants alphabetically. The launcher
saves the selected view.

For models with the same date, the last entry in the publication list appears first.

## Catalog and release checks

The launcher checks the [project index](https://ninfer-all.selit.ski/v1/updates.json)
in the background at startup and every 24 hours. **Manual only** disables scheduled release
checks. The catalog check still runs at startup. The launcher sends no list
of installed models. It verifies each manifest against the SHA-256 in the index.
If a request fails, the launcher keeps the last verified copy.
The application includes a catalog for first use offline.

**Updates** shows the last successful check for the server, launcher and
catalog in your local date and time format. **Checked** means the service
confirmed the data during this session. **Cached** shows the time of the
previous check if available. If a check fails, the time stays the same.
With **Manual only**, the startup check updates only the catalog time.

**Built-in catalog** identifies the copy that ships with the launcher.
The catalog row shows the model count and the first 12 digits of its SHA-256.
In **Model catalog**, open the **Updates** tab to see which catalog the
launcher used to compare your files.
Select **Refresh catalog** to request a fresh index and download the catalog
again, even if the digest matches. This also checks the server and launcher
versions. The launcher checks each channel separately.

If a check fails, **Updates** shows which data the launcher could not
verify. A failed index request affects the entire check. You can still
use the last verified data. For a DNS error, check the network connection.
For HTTP 429 or a temporary service error, wait before you select
**Check again**. If the launcher cannot save the update data, check
the permissions and free space in the data directory.

Server files come from GitHub Releases. Model downloads start on Hugging Face.
If a model download fails, **Updates** shows the file, the source and the
reason. Select **Download from Hugging Face** to try the original source.
You can also select a local file or choose the public mirror. To search
Pirate Face, open it in your browser and select the downloaded file on disk. Only these explicit actions
contact the mirror or search service. The launcher checks the file size and
SHA-256 before installation. It keeps your original local file.

### Resume a download

Select **Cancel download** to stop a transfer. To continue after cancellation,
a failed connection or an exit, select the same download in the same folder.
For a model, use the same launcher data directory. Select a local source file
again if the launcher asks for it.

The launcher keeps network downloads in `.ninfer-<sha256>.part` files.
It stores these files next to the server folder or in the top-level model
folder. It keeps completed volumes until it assembles the server archive.
For a model with components, it keeps each download until the full set
passes verification. These files use disk space. To discard them, close
the launcher and remove only the unwanted `.part` files.

During a download, the progress bar shows the total for the set of files.
It includes saved bytes when the source accepts a request for the remaining
data. **Checking SHA-256**, **Copying** and **Joining volumes** each show
separate progress for the current file or archive. The cancel button
names the current step. Cancelling any step stops the entire operation.
A cancelled check keeps the downloaded file. The next attempt checks
it again from the start. If the file system cannot create a hard link, the
launcher needs space for a second copy of the archive.

If the source rejects the range, the launcher requests
the full file. It checks the size and SHA-256 before installation. If the
checksum fails, it removes the damaged download. A prepared update has
separate temporary files. If you discard that update, you may need to download
the files again. If you add or change a file while a confirmation or source
prompt is open, the launcher can leave the temporary folder in place.

During server installation, **Extracted** shows how much data the launcher
wrote to disk. The archive size does not tell you the size of the extracted files.
Select **Cancel extraction** to stop the installation. You must download the
archive again for the next attempt. If the launcher stopped a running server
for the update, it tries to restart that server with its original settings.

If you cancel extraction or extraction fails, the launcher removes the staged
archive and the files it created, including an incomplete file.
If the launcher finds a changed or unexpected file, it leaves the folder
in place. Move unrelated files out of the folder before you try again.

## Model components

### Choose files for a profile

In **Basic**, review **Launch components** below the model name. Each row
shows the type, name and startup option. A file on disk can be off in the
profile. Turn it on to include it in the next launch. **Download and enable**
adds the component to the draft after download and verification. To download
without changing the draft, use **Files** in the catalog.

- Use **Format** to choose an n-gram table. When the default table is absent,
  the launcher prefers an installed alternative. An explicit table selection
  takes precedence. The expert option `--no-ngram-table` bypasses this requirement.
- A drafter sets `--draft-model` and `--spec`. DSpine also needs a proposal
  width. The launcher uses [seven drafts](https://iamwavecut.github.io/ninfer-all/docs/drafting.html)
  if you have not set a width. DMTP uses the server default.
- Use **Configure files** for local adapters, control vectors and grafts.
  **Expert** shows the model and a summary above the option search.
  **Components** opens the full file list. The summary includes the model
  and components from `--config`. A lock on a selected component identifies
  a file setting. Select its row to inspect the configuration files.
  If a change to an external file affects the running configuration, review
  the settings and restart the server before you update an active file.

Select **Save profile** to update the profile. Changing the draft leaves an active
server on its original files. Review the running selection and confirm the
restart to use the new draft.

### Edit individual files

Select **Configure files** in **Basic** or **Components** in **Expert**.
For a model with no components, select **Add components**. To see the
download options of a catalog model, select **Model files**.

1. Select **Add file**, then the type of component. Choose the file.
   For a different model checkpoint, use the model selector in **Basic**.
   The launcher checks the role of files from the catalog. For a local
   Muse Glimmer model with an embedded ablation, select the original
   model before you add a LoRA. The launcher reads the component list
   from the model header. It cannot detect edits merged into the weights.
2. Enter a scale for a LoRA or control vector. You can use the decimal
   separator of your operating system. The server uses 1 by default.
   At 0, the file stays in the profile with no effect at startup.
   The path cannot contain a comma because the server uses commas
   to separate files. For a graft, enter a unique name without `=`.
   Keep the JSON file for the graft beside the selected file.
   For an external drafter, select **DSpine** or **DMTP** after you
   choose the file. The menu shows the modes available for this model.
   DMTP accepts 2 to 7 drafts. If your previous width falls outside
   this range, the menu shows the change to 7 before you select DMTP.
3. Select a row to change its scale or name. Open its **…** menu to
   move the file within its type, copy its path or remove it from this
   profile. Removing a file leaves it on disk. Use **Reset scale** to
   restore the scale of 1.
4. Save the profile. Check the LoRA IDs in your client after a change
   to the file order. The server numbers the adapters from 0 in launch
   order, including adapters with custom scales. The limit is eight
   LoRA adapters per model.

**Load LoRA without applying** sets all startup scales to 0. The profile
keeps your scales. Clients can set a scale for each adapter in a request.
For control vectors, **Control vector layer range** applies to all files.
Enter two layer numbers with a space between them. For example, `2 8`
includes layers 2 through 8. The first number must be at least 1.
The server requires at least one vector in the selected range.

In the graft menu, select **Set as default** to use that graft for
requests that omit `graft`. **Clear default** removes the selection.
With LoRAs or control vectors, use only a `prefill_kv` graft.
See [Grafts and adapters](https://iamwavecut.github.io/ninfer-all/docs/adapters.html)
for file formats and model support.

For a locked list, open [Configuration files](#configuration-files).
Use **Copy settings into profile** to edit the list independently.
The launcher preserves the original files.

### Storage and compatibility

The catalog keeps each model and its private files under
`models/<model-key>/` in the application data directory. Reusable tables, loop adapters, drafters and LoRAs
have one copy in `models/_shared/<component-key>/`.
Expand **Shared file** to see its path and compatible models. The download
size excludes matching files. The launcher checks the SHA-256 digest before
it reuses a file. Downloading files leaves the profile draft unchanged.
An update to a shared file needs a confirmed restart if the running server
uses that file.

If the catalog detects earlier downloads in the top-level model directory
or shared adapters in a model's own directory,
stop the server and select **Organize files**. The launcher checks the
recorded digests, creates hard links in the new directories, saves the new
paths in its profiles, then removes the original links. This requires a
file system that supports hard links. Update any external configuration
files that refer to the original paths.

Only one table, one loop adapter and one drafter can be active per model. DMTP
cannot run with a loop adapter or Vision. A Qwen3.8-27B profile can use
its loop adapter and its DSpine drafter together.

The [shared catalog](https://github.com/iamwavecut/ninfer-all/blob/master/catalog/models.json)
lists required tables, replacements, drafters, LoRAs and loop
adapter targets for [Qwen3.8](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html),
[Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/looped-flash.html),
[Qwen4](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen4.html) and
[DeepSeek](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html). It does not infer a match from
a similar file name. A DMTP target needs its MTP block. Check the
[drafting requirements](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dmtp-drafting)
and the [adapter restrictions](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters)
before combining components. The server validates the actual artifacts.
You can also select local overlays, LoRAs, control vectors and grafts.

## Addresses and logs

Open **Diagnostics** or select **API addresses** in the status bar.
**Clients** shows base URLs and common request URLs. Use **All routes**
to filter by method, path, title or group. You can search for the title
or group in English or in the interface language. Select a row to copy its URL.
For paths with a variable, enter the ID and check the preview first.
Copying a URL sends no request and includes no credentials.

While the server runs, the addresses use its launch settings. After it
stops, the preview uses the draft. If the server listens on all addresses,
select a local interface. The statistics port lists only `/health`, `/stats`,
`/v1/load` and `/metrics`. The launcher reads the server index at `GET /v1`
and uses the version and launch flags to identify known restrictions.
An unconfirmed route can depend on the build.

**Log** shows recent process output and, when `--request-log-jsonl` is set,
up to eight complete events from the last 128 KiB of that file. The event
list excludes request text. Check process output before sharing it.

## Server monitor

Open **Diagnostics** and select **Monitor**. During startup, check the
process ID, the listening address and the model status. The launcher checks
that its child process owns the API listener and the separate statistics
listener, if configured, before each poll. On Linux, this check needs access
to the child's socket descriptors and TCP tables in `/proc`. If the launcher
cannot confirm the listeners, it skips the poll. Use **Log** to check startup.

An HTTP 503 with `model_loading` means that startup is in progress.
An unavailable model, a connection error and a process exit have separate
indications. The server can still be running when the model is unavailable.
A router can be ready before it loads a model. Monitoring does not load or
wake a model. With a router, the readings refer to the current default model.

When the server is ready, the footer on **Monitor** shows its process ID,
uptime and API address. After a change to the launch settings, use the
restart button in the footer to apply the change. The launcher asks for
confirmation before it stops the process.

The chart shows up to 30 consecutive readings. Point at a bar to see its
rate. The launcher divides the increase in committed decode tokens by the
elapsed server time between two `/v1/load` samples. A zero means that the
counter did not advance. A dash means that the launcher needs a second
sample. A new process, a change of model, a missing sample or a counter
reset clears the chart. The request and queue bars use the limits reported
by the server. GPU readings depend on the driver. VRAM includes memory
used by other processes.

## GPU measurements

The GPU list shows NVIDIA devices in CUDA order. The number beside each
name is the index the server receives. Filtering does not renumber the
devices. The launcher queries the driver in the background. It checks the
driver version, compute mode and architecture against the selected CUDA
backend. For portable packages it reads each installed backend’s
`architectures.txt`. Before installation or with a custom build without this
manifest, it uses the standard release targets. Restart the launcher after
changing which devices CUDA can see. Memory requirements depend on the model.

In **Diagnostics**, select **GPU profiling** to set the
[GPU profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html)
for the next server start. Selecting a mode changes the draft.

- **Automatic** checks the GPU at startup and tests additional choices
  between requests. A test in progress can delay a new request.
- **At startup only** skips background tests and their saved choices.
- **No measurements** uses compiled routes only.
- **Full calibration** repeats the full measurement at each startup.

For a **one-time calibration**, stop the server, free the GPU and select
the card to measure. This selection does not change the launch device or
the startup mode. The launcher runs `ninfer-calibrate --device N --no-report`.
It passes a custom `--device-profile-path` as `--out` and uses the CUDA
backend selected for the draft.

### Review a calibration report

A calibration saves the profile on your computer. To share the
[measurements from this run](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#optional-calibration-reports)
with the developer, follow these steps.

1. Select **Prepare a report for review without sending it**, then start
   the calibration. This adds `--print-report`. If the server package does
   not list this option in `help/ninfer-calibrate.txt`, you can still
   calibrate locally.
2. Check the GPU and the recipient. **Show JSON** displays the report.
   **Copy JSON** copies the exact request body. Neither action contacts the
   recipient.
3. Select **Keep local** to discard the report, or **Send report** and
   confirm. Only confirmation starts the HTTPS submission. You can leave
   this tab and return while the launcher is open.
4. If the receiver does not confirm delivery, select **Retry sending** and
   confirm to send the same data again. This does not run the calibration
   again. You can also finish without retrying.

The launcher keeps the report in memory until you discard it, the receiver
accepts it or you exit. It never saves consent or schedules a retry. The
local profile stays available in all cases.

## Update the launcher

A build that includes the publisher's public key can install signed Desktop
updates. Local preview builds without a key show a link to the release on
GitHub when the index lists a newer version. They cannot install it.

1. Open **Updates**. Check the launcher version, the proposed version and the
   download size. Select **Download update**. To download future updates when
   a version check finds one, turn on **Download launcher updates automatically**.
   This option is off by default. **Settings** controls the check interval.
2. Keep using the server. You can cancel the download or cancel a prepared
   update. A cancellation skips automatic downloads of that version. You can
   select it again manually.
3. Exit the application and open it again with the same data directory.
   Closing to the tray keeps the current version. The usual exit confirmation
   applies if the server is running.

The installed executable starts a verified copy under `launcher/<platform>`
in the data directory. This also works with a read-only installation. The
Debian package manager still owns the original executable. The version in
**About** is the running version. The `--version` switch reports the version
of the executable you specify.

The launcher keeps the previous copy and a snapshot of `settings.json` until
the candidate draws its first frame. For a tray start, the launcher draws
this frame off screen. If the candidate exits early, fails verification or
does not draw a frame within 60 seconds, the launcher restores the snapshot
and starts the previous version. After an interrupted trial, open the launcher
again for recovery. A pending server or model recovery takes priority.
After a successful start, the launcher keeps a second copy of the signed
record for the active version. If the main record is missing or damaged,
the launcher can verify and start the active version offline. If both records are
unreadable, the installed application opens. Download the update again
to select a verified version. Do not start the files in the data directory
directly.

### Publish a Desktop release

The [Desktop workflow](https://github.com/iamwavecut/ninfer-all/actions/workflows/desktop.yml)
checks pull requests and builds on six native runners. A push to master
compares the launcher and its build inputs with the tag of the last
published Desktop release. A failed build, a draft or a server release
does not advance this baseline. Catalog changes alone do not publish
Desktop. A manual run builds all targets and can publish only from master
when Desktop inputs have changed.

The workflow checks each native executable and both Debian packages.
The publisher job needs the `DESKTOP_SIGNING_KEY` environment secret
in `desktop-publisher` on master. This is an Ed25519 PEM private key.
Keep the corresponding public key in `desktop/publisher.hex`. The job
checks the key pair, signs all packages and compares the uploaded files
with the local digests before it publishes the draft. It sets
`make_latest` to `false`. A release reserves a daily sequence number in UTC.

### Signed Desktop packages

For a release build, set `DESKTOP_RELEASE` to `YYYY-MM-DD.N` and
`DESKTOP_UPDATE_KEY` to the 32-byte Ed25519 public key in lowercase hex
when you configure CMake. The key must come from the publisher. The launcher
does not accept a replacement key from the download service.

Use the [Desktop release channel](https://github.com/iamwavecut/ninfer-all/blob/master/catalog/README.md)
and the tag `desktop-YYYY-MM-DD.N`. Keep the original versioned asset names.
Use the target suffixes in [Install the launcher](#install-the-launcher).
On Windows and Linux, put the executable and `licenses/` at the archive
root. On macOS, keep the application bundle with the executable under
`Contents/MacOS/` and the licenses under `Contents/Resources/licenses/`.
Include `licenses/LICENSE`. A Debian installer uses the same executable
and signing target as its portable archive.

Publish a second asset with `.sig` appended to each archive name. Its first
line is the SHA-256 digest of the final executable in the archive. Its second
line is the Ed25519 signature. Use lowercase hex and terminate each line with
LF (194 bytes in total). Sign the following UTF-8 fields in order, with LF
after each field, including the last one.

1. Literal `NInfer-all desktop v1`
2. Full Desktop tag
3. Target, for example `windows-x64`
4. Exact archive file name
5. Archive size in bytes as decimal digits
6. Archive SHA-256 in lowercase hex
7. Executable SHA-256 in lowercase hex

The launcher checks the size and SHA-256 of both assets against the release
manifest. It verifies the signature before it downloads the archive. It checks
the extracted executable against the signed digest and repeats the signature
and executable checks before launch.

## Limitations

Local builds without the publisher key cannot install signed updates.
The original server reference and parser diagnostics are in English.
Process logs and low-level system messages keep their original language.
The server makes the final decision about model-specific limits.
A process restart ends active requests.

## Recovery after an interrupted update

Use one launcher per data directory. The server and calibration utility
keep the directory lock while they run. If a child process survives a
launcher crash, stop it before you reopen the launcher. The launcher
does not kill another process during recovery.

If the launcher cannot open the data directory, check the path and its
read and write permissions. A file at that path can prevent the launcher
from creating the directory.

If the launcher cannot load `settings.json`, the startup dialog shows the
file path. The launcher leaves the file in place. Check that you can read
the file. If the file contains invalid data, restore a valid backup before
you start the launcher again.

Before it replaces a server folder or model files, the launcher records
the file names and identities in `settings.json`. It keeps the original
files until the replacement server reports the expected build and passes
the health check. A single-model server must return its load report and
match the previous model ID when known. A router must return its API
index and either a load report or an idle model status. If the server
was stopped, the launcher commits the change after file verification.

After a launcher crash, open the launcher with the same data directory.
It restores an uncommitted set of files and the previous server path.
For a committed update, it keeps the new files and finishes cleanup.
If cleanup stops after installation or rollback, open **Updates** to see
the file path. After you fix the problem, select **Retry cleanup** to finish
cleanup. This does not reinstall the update or restart the server.
If a file changed during the health check, the launcher can stop the
rollback. You can still save your profile. The launcher blocks server
starts, GPU calibration and further installation until recovery succeeds.

If recovery stops, keep the staging folder and `settings.json`. Check the
path in the dialog.

- If you moved an original file, put the same file back at that path.
  A copy with the same name can have a different file identity.
- If the dialog identifies an extra file, move that file outside the update
  folders. Leave the other files in place.
- If access failed, close programs that use the file and check write access.
- If the update record is damaged, check the `replacement` entry in
  `settings.json`. Keep the backups until the record matches the files on disk.

After you correct a file conflict, select **Check again** in the dialog or
the status bar. If you corrected the update record, close the launcher and
open it again with the same data directory. After a successful rollback,
start the server when you are ready.

Recovery does not start the server. After a crash, the launcher can restore
the draft from the last normal exit. You can lose more recent edits.
An interruption before replacement can leave a staged download. An interruption
after a server move can leave the original copy. This procedure covers a
launcher process exit. It does not guarantee recovery after power loss.

Run `ninfer-desktop --help` for diagnostic options in the interface language.
The launcher uses the system language if it has no saved language or cannot read the settings.
Use `ninfer-desktop --language ru --help` to request Russian for this command.
The command does not open a window or change saved settings.
Use a separate directory for window captures, for example
`ninfer-desktop --data-dir build/ui-test --capture build/shots --language en --theme dark`.
The capture checks rendering during resize, scroll motion, the option menu and draft
retention across a switch to software drawing. It does not start inference.

On Wayland, also run `SDL_VIDEO_DRIVER=wayland ninfer-desktop --cpu --data-dir build/ui-test`
in a desktop session. Take a screenshot with the desktop's screenshot tool.
Check that the window shows its contents on startup, after a resize and after
you restore it from the notification area. Change the display scale with
an unsaved setting and check that the setting and the server controls stay
visible. Repeat with the window hidden. Restore it from the notification
area and move it between displays with different scales.
The launcher captures each frame before the compositor displays it. A
capture cannot detect an empty window on the desktop.
