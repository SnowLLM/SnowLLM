import { t, onLanguageChange } from "./i18n.js"
import { installReleases, supportsTarget, usesSnowTensor } from "./install-releases.js?v=snow-tensor-050"

  var RUNTIME_LINE = 'python -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ '
    + '"rocm-sdk-core==7.14.0"';
  function runtimeCommand(gpu, version) {
    if (version && !usesSnowTensor(version)) {
      return 'python -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ '
        + '"torch[device-' + gpu + ']==2.12.0+rocm7.14.0" "torchvision==0.27.0+rocm7.14.0"\n';
    }
    return RUNTIME_LINE + "\n";
  }
  var SNOWLLM_LINE = 'python -m pip install --upgrade ';
  var CURL_LINE = 'curl -fsSL https://snowllm.dev/install.sh | sh';

  var platform = [navigator.userAgentData?.platform, navigator.platform, navigator.userAgent]
    .filter(Boolean).join(" ");
  var choice = { os: /Windows|Win32|Win64/i.test(platform) ? "windows" : "linux",
    channel: "stable", how: "script", gpu: "gfx1151", apu: "ryzen-ai-max" };
  var releaseCache = new Map();
  var displayedReleases;
  var cmdEl = document.getElementById("install-cmd");
  var copyBtn = document.querySelector('[data-copy="panel-install"]');
  var targetEl = document.getElementById("install-target");
  var params = new URLSearchParams(location.search);
  var stableEl = document.getElementById("stable-version");
  choice.version = params.get("version");
  var apus = Array.from(targetEl.options);
  var axes = { channel: ["stable", "dev"], os: ["linux", "windows", "wsl2"], how: ["script", "pip", "sandbox"],
    gpu: apus.map(function (option) { return option.dataset.target; }) };
  Object.keys(axes).forEach(function (axis) {
    var value = params.get(axis === "gpu" ? "target" : axis);
    if (axes[axis].includes(value)) choice[axis] = value;
  });
  var initialApu = apus.find(function (option) { return option.value === params.get("apu"); })
    || apus.find(function (option) { return option.value === choice.apu && option.dataset.target === choice.gpu; })
    || apus.find(function (option) { return option.dataset.target === choice.gpu; });
  choice.apu = initialApu.value;
  choice.gpu = initialApu.dataset.target;

  function saveChoice() {
    var url = new URL(location.href);
    url.searchParams.set("os", choice.os);
    url.searchParams.set("how", choice.how);
    url.searchParams.set("channel", choice.channel);
    url.searchParams.set("target", choice.gpu);
    url.searchParams.set("apu", choice.apu);
    if (choice.channel === "stable" && choice.version) url.searchParams.set("version", choice.version);
    else url.searchParams.delete("version");
    history.replaceState(null, "", url);
  }

  function releasesFor(packageName) {
    if (!releaseCache.has(packageName)) {
      releaseCache.set(packageName, { state: "loading", stable: [], dev: null });
      loadReleases(packageName);
    }
    var releases = releaseCache.get(packageName);
    if (displayedReleases !== releases) {
      displayedReleases = releases;
      var options = releases.stable.map(({ version, date }) =>
        new Option(date ? version + " · " + date : version, version));
      if (!options.length) options.push(new Option());
      stableEl.replaceChildren(...options);
    }
    return releases;
  }

  function renderInstall() {
    var sandbox = choice.how === "sandbox";
    var packageName = sandbox ? "snowllm-sandbox" : "snowllm";
    var releases = releasesFor(packageName);
    var releaseState = releases.state;
    var stable = releases.stable[0]?.version;
    if (releaseState === "ready") {
      for (const option of stableEl.options) option.disabled = !supportsTarget(option.value, choice.gpu);
      if (choice.version && !releases.stable.some(release =>
        release.version === choice.version && supportsTarget(release.version, choice.gpu))) choice.version = null;
      stable = choice.version || stable;
      stableEl.value = stable || "";
    }
    var channelVersions = { stable: stable, dev: releases.dev };
    var channelButtons = Array.from(document.querySelectorAll('.opts[data-axis="channel"] .opt'));
    channelButtons.forEach(function (button) {
      button.hidden = button.dataset.value === "dev" && releaseState === "ready" && !releases.dev;
      button.disabled = button.hidden || !supportsTarget(channelVersions[button.dataset.value], choice.gpu)
        || (releaseState === "ready" && !channelVersions[button.dataset.value]);
    });
    if (releaseState === "ready" && !releases.dev && choice.channel === "dev") choice.channel = "stable";
    var available = channelButtons.find(function (button) { return !button.disabled; });
    if (!channelButtons.some(function (button) {
      return button.dataset.value === choice.channel && !button.disabled;
    }) && available) {
      choice.channel = available.dataset.value;
    }
    var pendingPin = choice.channel === "stable" && choice.version && releaseState !== "ready";
    var blocked = !supportsTarget(channelVersions[choice.channel], choice.gpu);
    var scriptBtn = document.querySelector('.opts[data-axis="how"] .opt[data-value="script"]');
    var windows = choice.os === "windows";
    var dev = choice.channel === "dev";
    scriptBtn.disabled = windows || (!sandbox && blocked);
    if (windows && choice.how === "script") choice.how = "pip";

    var versionStatus = t(releaseState === "loading" ? "common.loading"
      : releaseState === "error" ? "install.versionUnavailable" : "install.noRelease");
    document.getElementById("stable-version-row").hidden = dev;
    stableEl.disabled = !stable || blocked;
    if (!releases.stable.length) stableEl.options[0].textContent = versionStatus;
    var devEl = document.getElementById("dev-version");
    devEl.removeAttribute("data-i18n");
    devEl.textContent = releases.dev ? "(" + releases.dev + ")" : versionStatus;

    document.querySelectorAll(".opts[data-axis]").forEach(function (group) {
      var axis = group.dataset.axis;
      group.querySelectorAll(".opt").forEach(function (b) {
        b.setAttribute("aria-pressed", !b.disabled && choice[axis] === b.dataset.value ? "true" : "false");
      });
    });

    targetEl.value = choice.apu;
    var scriptArgs = [];
    if (dev) scriptArgs.push("--channel dev");
    else if (stable) scriptArgs.push("--version " + stable);
    if (choice.gpu !== "gfx1151") scriptArgs.push("--target " + choice.gpu);
    var curl = CURL_LINE + (scriptArgs.length ? " -s -- " + scriptArgs.join(" ") : "");
    var packageSpec = dev ? "--pre " + packageName
      : stable ? '"' + packageName + '==' + stable + '"' : packageName;
    var pip = SNOWLLM_LINE + packageSpec;
    var missing = releaseState === "ready" && !channelVersions[choice.channel];
    var install = "";
    if (!missing && !blocked && !pendingPin) {
      if (choice.how === "script") install = curl;
      else if (sandbox) install = pip + "\nsnowllm-sandbox install --target " + choice.gpu;
      else install = runtimeCommand(choice.gpu, channelVersions[choice.channel]) + pip;
    }
    cmdEl.textContent = install.replace(/^(?=.)/gm, "$ ");
    copyBtn.disabled = !install;
    document.getElementById("start-cmd").textContent = copyBtn.disabled ? "" : "$ snowllm webui";
    document.getElementById("copy-start").disabled = copyBtn.disabled;
    document.getElementById("guides-label").textContent = t(choice.os === "linux" ? "install.usefulLink" : "install.usefulLinks");
    document.getElementById("docker-guide").hidden = sandbox;
    document.getElementById("sandbox-guide").hidden = !sandbox;
    document.getElementById("windows-guide").hidden = !windows;
    document.getElementById("wsl-guide").hidden = choice.os !== "wsl2";
  }

  document.querySelectorAll(".opts[data-axis] .opt").forEach(function (button) {
    button.addEventListener("click", function () {
      if (button.disabled || button.hidden) return;
      choice[button.parentNode.dataset.axis] = button.dataset.value;
      if (cmdEl) renderInstall();
      saveChoice();
    });
  });

  stableEl.addEventListener("change", function () {
    choice.version = stableEl.value;
    renderInstall();
    saveChoice();
  });

  targetEl.addEventListener("change", function () {
    choice.apu = targetEl.value;
    choice.gpu = targetEl.selectedOptions[0].dataset.target;
    renderInstall();
    saveChoice();
  });

  if (cmdEl) renderInstall();

  document.querySelectorAll(".copy").forEach(function (button) {
    button.addEventListener("click", function () {
      var pre = document.getElementById(button.dataset.copy).querySelector("pre");
      var text = pre.textContent.replace(/^\$ /gm, "").trim();
      function done(label) {
        button.textContent = label;
        setTimeout(function () { button.textContent = t("common.copy"); }, 1600);
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () { done(t("common.copied")); }, function () { done(t("common.select")); });
      } else {
        done(t("common.select"));
      }
    });
  });

onLanguageChange(renderInstall)

async function loadReleases(packageName) {
  const pending = releaseCache.get(packageName)
  const controller = new AbortController()
  const timeout = setTimeout(() => controller.abort(), 8000)
  try {
    const response = await fetch(`https://pypi.org/pypi/${packageName}/json`, { signal: controller.signal })
    if (!response.ok) throw new Error("Cannot load PyPI releases")
    const releases = installReleases(await response.json(), packageName)
    releaseCache.set(packageName, { ...releases, state: "ready" })
  } catch {
    releaseCache.set(packageName, { ...pending, state: "error" })
  } finally {
    clearTimeout(timeout)
  }
  if (displayedReleases === pending) {
    const previousChannel = choice.channel
    const previousVersion = choice.version
    renderInstall()
    if (choice.channel !== previousChannel || choice.version !== previousVersion) saveChoice()
  }
}
