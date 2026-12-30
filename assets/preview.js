// Gradio supplies the root of this HTML component as element.
const video = element.querySelector('video');
const cover = element.querySelector('.cover');
const scenes = [...element.querySelectorAll('.timeline button')];
const warning = element.querySelector('[role="status"]');

function selectScene(time) {
    const current = scenes.findLast(button => Number(button.dataset.start) <= time);
    for (const button of scenes) {
        if (button === current) button.setAttribute('aria-current', 'true');
        else button.removeAttribute('aria-current');
    }
}

function showCover() {
    video.controls = false;
    cover.hidden = false;
    selectScene(0);
}

async function playFrom(button) {
    warning.hidden = true;
    const fromCover = document.activeElement === cover;
    try {
        video.currentTime = Number(button.dataset.start);
        await video.play();
        cover.hidden = true;
        video.controls = true;
        if (fromCover) video.focus({preventScroll: true});
    } catch (error) {
        if (error.name === 'AbortError') return;
        showCover();
        warning.hidden = false;
    }
}

cover.addEventListener('click', () => playFrom(scenes[0]));
for (const button of scenes) button.addEventListener('click', () => playFrom(button));
video.addEventListener('timeupdate', () => selectScene(video.currentTime));
video.addEventListener('ended', () => {
    video.load();
    showCover();
});

// Gradio keeps inactive tabs mounted. Silence the example on a tab switch.
new ResizeObserver(() => {
    if (!video.getClientRects().length) video.pause();
}).observe(video);
