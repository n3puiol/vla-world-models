// Domain tabs for the video gallery: show one domain at a time and keep the
// hidden panels' videos paused so nothing streams in the background.
document.addEventListener('DOMContentLoaded', function () {
  var tabs = document.querySelectorAll('.domain-tabs li');

  function activate(tab) {
    tabs.forEach(function (t) { t.classList.remove('is-active'); });
    tab.classList.add('is-active');

    document.querySelectorAll('.tab-panel').forEach(function (panel) {
      var isTarget = panel.id === 'tab-' + tab.dataset.tab;
      panel.classList.toggle('is-active', isTarget);
      if (!isTarget) {
        panel.querySelectorAll('video').forEach(function (v) { v.pause(); });
      }
    });
  }

  tabs.forEach(function (tab) {
    tab.addEventListener('click', function () { activate(tab); });
  });

  // Autoplay a clip once it scrolls into view, pause it again when it leaves.
  if ('IntersectionObserver' in window) {
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        var video = entry.target;
        if (entry.isIntersecting) {
          var playing = video.play();
          if (playing && playing.catch) { playing.catch(function () {}); }
        } else {
          video.pause();
        }
      });
    }, { threshold: 0.35 });

    document.querySelectorAll('.tab-panel video').forEach(function (video) {
      observer.observe(video);
    });
  }
});
