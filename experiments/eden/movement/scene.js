(() => {
  'use strict';

  window.createScene = function createScene(container) {
    const T = window.THREE;
    const renderer = new T.WebGLRenderer({ antialias: true, alpha: false });
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = T.PCFSoftShadowMap;
    const canvas = renderer.domElement;
    canvas.style.cssText = 'display:block;width:100%;height:100%;touch-action:none;cursor:grab';
    container.appendChild(canvas);

    const scene = new T.Scene();
    const camera = new T.OrthographicCamera(-6, 6, 4, -4, 0.1, 80);
    scene.background = new T.Color(0xbce4dc);
    scene.add(new T.HemisphereLight(0xfff9e6, 0xc2d5dc, 1.88));
    const sun = new T.DirectionalLight(0xfff1d8, 2.05);
    sun.position.set(-5, 10, 4);
    sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024);
    Object.assign(sun.shadow.camera, { left: -6, right: 6, top: 6, bottom: -6, near: 1, far: 25 });
    sun.shadow.camera.updateProjectionMatrix();
    sun.shadow.normalBias = 0.017;
    sun.shadow.bias = -0.00035;
    scene.add(sun);

    const { sin, cos, PI, abs, max, min } = Math;
    const clamp = (x, a, b) => max(a, min(b, x));
    let seed = 197;
    const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const pick = list => list[Math.floor(rand() * list.length)];
    const group = (parent, x = 0, y = 0, z = 0) => {
      const g = new T.Group();
      g.position.set(x, y, z);
      parent.add(g);
      return g;
    };
    const materials = new Map([[0xffffff, new T.MeshStandardMaterial({ roughness: 0.91 })]]);
    const geometries = new Set();
    const rock = new T.DodecahedronGeometry(1);
    const soft = new T.IcosahedronGeometry(1, 1);
    const stick = new T.CylinderGeometry(0.8, 1, 1, 9);
    const cone = new T.ConeGeometry(1, 1, 8);
    const cube = new T.BoxGeometry();
    function shape(parent, geometry, color, x, y, z, w = 1, h = 1, d = 1) {
      if (!materials.has(color)) materials.set(color, new T.MeshStandardMaterial({ color, roughness: 0.91 }));
      const mesh = new T.Mesh(geometry, materials.get(color));
      mesh.position.set(x, y, z);
      mesh.scale.set(w, h, d);
      mesh.castShadow = mesh.receiveShadow = true;
      geometries.add(geometry);
      parent.add(mesh);
      return mesh;
    }
    // A shallow extrusion with a softened rim keeps the seams visible at grazing angles.
    function slab(size, height, radius, bevel) {
      const e = size / 2 - bevel, k = e - radius;
      const path = new T.Shape();
      path.moveTo(-k, -e);
      path.lineTo(k, -e);
      path.quadraticCurveTo(e, -e, e, -k);
      path.lineTo(e, k);
      path.quadraticCurveTo(e, e, k, e);
      path.lineTo(-k, e);
      path.quadraticCurveTo(-e, e, -e, k);
      path.lineTo(-e, -k);
      path.quadraticCurveTo(-e, -e, -k, -e);
      return new T.ExtrudeGeometry(path, {
        depth: height - 2 * bevel, bevelThickness: bevel, bevelSize: bevel,
        curveSegments: 4, bevelSegments: 2
      }).rotateX(-PI / 2).translate(0, bevel - height, 0);
    }
    // Group the many small plants and shoreline details into one draw per geometry.
    function batch(parent) {
      const sets = new Map();
      for (const child of parent.children) {
        if (!sets.has(child.geometry)) sets.set(child.geometry, []);
        sets.get(child.geometry).push(child);
      }
      parent.clear();
      for (const [geometry, items] of sets) {
        const mesh = new T.InstancedMesh(geometry, materials.get(0xffffff), items.length);
        items.forEach((item, i) => {
          item.updateMatrix();
          mesh.setMatrixAt(i, item.matrix);
          mesh.setColorAt(i, item.material.color);
        });
        mesh.castShadow = mesh.receiveShadow = true;
        parent.add(mesh);
      }
    }

    const cell = 1.3;
    const world = n => (n - 2) * cell;
    const water = shape(scene, cube, 0x9fdad6, 0, -0.65, 0, 100, 0.1, 100);
    water.castShadow = false;
    const ripples = group(scene);
    for (let i = 0; i < 175; i++) {
      const x = rand() * 19 - 9.5, z = rand() * 19 - 9.5;
      if (max(abs(x), abs(z)) < 3.75) continue;
      shape(ripples, rock, pick([0xc6ebe3, 0xb6e6dd, 0xffffff]), x, -0.597, z,
        0.05 + rand() * 0.19, 0.007, 0.022 + rand() * 0.019);
    }
    batch(ripples);
    ripples.children.forEach(m => { m.castShadow = false; });
    shape(scene, slab(7.32, 0.53, 0.64, 0.09), 0xc6996a, 0, -0.2, 0);
    shape(scene, slab(7.42, 0.26, 0.59, 0.09), 0x7ab669, 0, -0.068, 0);
    const field = group(scene);
    const tile = slab(1.271, 0.13, 0.059, 0.024);
    for (let x = 0; x < 5; x++) {
      for (let z = 0; z < 5; z++) {
        const tint = (x + z) % 2 ? 0xb0d978 : 0xbcdf85;
        shape(field, tile, tint, world(x), 0, world(z));
        for (let i = 0; i < 3; i++) {
          const px = world(x) + rand() - 0.5, pz = world(z) + rand() - 0.5;
          shape(field, rock, pick([0xd2e995, 0xa1cf70]), px, 0.002, pz, 0.055, 0.009, 0.031);
        }
      }
    }
    const greens = [0x539956, 0x77b750, 0x94c75a, 0x4c985d];
    function tuft(x, z, s) {
      for (let i = -1; i <= 1; i++) {
        shape(field, cone, pick(greens), x + i * 0.05, s * 0.42 - 0.075, z + rand() * 0.09,
          0.047, s * (1 - abs(i) * 0.18), 0.04).rotation.z = -i * 0.42;
      }
    }
    for (let side = 0; side < 4; side++) {
      const a = side * PI / 2;
      for (let i = 0; i < 36; i++) {
        const u = (i + rand()) * 6.6 / 36 - 3.3, v = 3.31 + rand() * 0.23;
        const x = u * cos(a) - v * sin(a), z = v * cos(a) + u * sin(a);
        if (rand() < 0.64) tuft(x, z, 0.14 + rand() * 0.23);
        if (rand() < 0.24) {
          const h = 0.13 + rand() * 0.12;
          shape(field, stick, 0x53863f, x, h / 2 - 0.04, z, 0.019, h + 0.08, 0.019);
          const c = pick([0xffdf65, 0xffefe1, 0xffba8a]);
          for (let j = 0; j < 5; j++) {
            const angle = j * 2 * PI / 5;
            shape(field, rock, c, x + 0.055 * cos(angle), h, z + 0.055 * sin(angle), 0.054, 0.043, 0.054);
          }
          shape(field, rock, 0xf1a93c, x, h + 0.034, z, 0.043, 0.035, 0.043);
        }
        if (rand() < 0.32) {
          const s = rand() * 0.24 + 0.09;
          shape(field, rock, pick([0x909e95, 0xdbd1b6, 0xb4baa8]), x * 1.13, -0.56, z * 1.13,
            s, s * 0.82, s * 0.85).rotation.y = rand() * PI;
        }
      }
    }
    batch(field);

    const trees = [];
    function tree(x, z, s, colors) {
      const g = group(scene, x, -0.11, z);
      g.scale.setScalar(s);
      shape(g, stick, 0x986337, 0, 0.57, 0, 0.145, 1.16, 0.145);
      for (let i of [-1, 1]) {
        shape(g, stick, 0x986337, i * 0.17, 0.87, 0, 0.065, 0.6, 0.065).rotation.z = -i * 0.71;
      }
      const leaves = [[0,1.64,0,0.69], [-0.42,1.32,0.04,0.49], [0.37,1.39,0.1,0.54], [0.05,1.39,-0.35,0.48]];
      leaves.forEach(([x, y, z, r], i) => {
        shape(g, rock, colors[i % colors.length], x, y, z, r, r * 1.12, r).rotation.y = rand() * PI;
      });
      batch(g);
      trees.push(g);
    }
    tree(-3.29, -3.22, 0.93, [0x6cb95e, 0x529d58, 0x84c55d]);
    tree(-3.43, -2.18, 0.57, [0x8cc055, 0x70a843, 0x99cd61]);
    tree(3.26, -3.27, 0.82, [0x509f6a, 0x459165, 0x6cb566]);

    function fruit(parent, kind) {
      const g = group(parent);
      const c = kind === 0 ? 0xef3038 : 0x8845cf;
      shape(g, soft, c, 0, 0, 0, 0.17, 0.174, 0.17);
      shape(g, stick, 0x624132, 0, 0.183, 0, 0.016, 0.106, 0.016).rotation.z = -0.23;
      shape(g, rock, 0x41823b, 0.078, 0.212, 0, 0.089, 0.035, 0.052).rotation.z = 0.46;
      shape(g, soft, kind ? 0xdba3ff : 0xffb6aa, -0.064, 0.084, 0.13, 0.031, 0.037, 0.016);
      batch(g);
      return g;
    }
    const food = group(scene);
    for (let i = 0; i < 2; i++) {
      const g = fruit(food, i);
      g.position.set(i ? 0.206 : -0.206, 0.205, 0);
      g.scale.setScalar(1.16);
    }
    const marker = group(food);
    shape(marker, cone, 0xfff9df, 0, 0, 0, 0.142, 0.21, 0.142).rotation.x = PI;
    shape(marker, cone, 0xfcad32, 0, 0.052, 0, 0.127, 0.17, 0.127).rotation.x = PI;
    marker.children.forEach(m => { m.castShadow = false; });

    const hero = group(scene);
    const body = group(hero, 0, 0.43);
    const torso = group(body);
    const skin = 0xffbf8b, coat = 0xe96a34, hair = 0x4c3028, pants = 0x354c62;
    shape(torso, stick, coat, 0, 0.238, 0, 0.258, 0.44, 0.189);
    shape(torso, soft, coat, 0, 0.395, 0, 0.254, 0.144, 0.176);
    shape(torso, stick, 0xfdb642, 0, 0.47, 0, 0.19, 0.089, 0.193);
    shape(torso, cube, 0x86472f, 0, 0.269, -0.206, 0.356, 0.407, 0.184);
    shape(torso, cube, 0xc17d47, 0, 0.371, -0.247, 0.384, 0.176, 0.151);
    shape(torso, cube, 0xe5b172, 0, 0.265, -0.326, 0.082, 0.116, 0.026);
    for (const side of [-1, 1]) {
      shape(torso, cube, 0x805036, side * 0.155, 0.33, 0.117, 0.045, 0.305, 0.059).rotation.z = -side * 0.14;
    }
    batch(torso);
    const head = group(body, 0, 0.745);
    shape(head, soft, skin, 0, 0, 0.028, 0.313, 0.335, 0.299);
    shape(head, soft, hair, 0, 0.103, -0.059, 0.356, 0.337, 0.334);
    shape(head, rock, hair, -0.105, 0.237, 0.177, 0.248, 0.159, 0.161).rotation.z = 0.26;
    shape(head, rock, hair, 0.181, 0.217, 0.165, 0.163, 0.145, 0.143);
    shape(head, soft, hair, -0.013, 0.308, -0.267, 0.199, 0.188, 0.181);
    for (const side of [-1, 1]) {
      shape(head, soft, skin, side * 0.296, -0.03, 0.009, 0.056, 0.078, 0.05);
      shape(head, soft, 0xf48f72, side * 0.177, -0.082, 0.258, 0.046, 0.024, 0.019);
    }
    shape(head, soft, 0x9e543a, 0, -0.115, 0.307, 0.043, 0.015, 0.012);
    batch(head);
    const eyes = [-1, 1].map(side =>
      shape(head, soft, 0x33251e, side * 0.114, -0.004, 0.303, 0.026, 0.046, 0.022));
    const legs = [], arms = [];
    for (const side of [-1, 1]) {
      const leg = group(body, side * 0.114, 0.04, 0);
      shape(leg, stick, pants, 0, -0.168, 0, 0.106, 0.36, 0.099);
      shape(leg, soft, 0x55392a, 0, -0.371, 0.04, 0.118, 0.107, 0.171);
      batch(leg);
      legs.push(leg);
      const arm = group(body, side * 0.243, 0.407, 0);
      shape(arm, soft, coat, 0, -0.089, 0, 0.098, 0.156, 0.097);
      shape(arm, stick, skin, 0, -0.265, 0, 0.065, 0.196, 0.064);
      shape(arm, soft, skin, 0, -0.361, 0, 0.077, 0.082, 0.076);
      batch(arm);
      arms.push(arm);
    }
    const held = [fruit(arms[1], 0), fruit(arms[1], 1)];
    held.forEach(g => {
      g.position.set(0, -0.399, 0.11);
      g.scale.setScalar(0.78);
      g.rotation.x = PI / 2;
      g.visible = false;
    });

    // A pair of little wooden Zs stays readable as the camera turns.
    const snooze = group(scene);
    for (const [x, y, size] of [[-0.52, 0, 0.23], [-0.89, 0.29, 0.35]]) {
      const ink = 0x204355;
      for (const side of [-1, 1]) {
        shape(snooze, cube, ink, x, y + side * size * 0.4, 0, size, size * 0.22, 0.04);
      }
      shape(snooze, cube, ink, x, y, 0, size * 1.14, size * 0.22, 0.04).rotation.z = PI / 4;
    }
    batch(snooze);
    snooze.children.forEach(m => { m.castShadow = m.receiveShadow = false; });

    let yaw = 0.49, pitch = 0.68, zoom = 1, aspect = 1;
    let frame, previousHand = -1, disposed = false;
    function positionCamera() {
      const span = 7.42 * (abs(cos(yaw)) + abs(sin(yaw)));
      const height = max(span * sin(pitch) + 2.48 * cos(pitch) + 0.5, (span + 1.12) / aspect) / zoom;
      const width = aspect * height;
      Object.assign(camera, { left: -width / 2, right: width / 2, top: height / 2, bottom: -height / 2 });
      camera.position.set(18 * sin(yaw) * cos(pitch), 0.52 + 18 * sin(pitch), 18 * cos(yaw) * cos(pitch));
      camera.lookAt(0, 0.52, 0);
      camera.updateProjectionMatrix();
      // Keep the playable area open when a corner tree comes round to the near edge.
      for (const g of trees) {
        const depth = g.position.x * sin(yaw) + g.position.z * cos(yaw);
        const scale = clamp((1.6 - depth) / 1.45, 0.05, 1);
        g.scale.y = g.scale.x * scale;
        g.visible = scale > 0.07;
      }
    }

    function draw() {
      if (disposed || !frame) return;
      const { x, y, hand, foodX, foodY, sleep = false, prevSleep } = frame;
      const prevX = sleep ? x : frame.prevX ?? x, prevY = sleep ? y : frame.prevY ?? y;
      const action = sleep ? 4 : frame.action;
      const progress = clamp(frame.progress ?? 1, 0, 1);
      // On waking, stand up before starting the next step or bite.
      const waking = prevSleep && !sleep;
      const t = waking ? max(0, (progress - 0.35) / 0.65) : progress;
      const smooth = t * t * (3 - 2 * t);
      const rest = sleep ? (prevSleep === false ? smooth : 1) : waking ? max(0, 1 - progress / 0.35) : 0;
      const dx = x - prevX, dy = y - prevY;
      const walking = dx !== 0 || dy !== 0;
      const stride = walking ? sin(2 * PI * t) : 0;
      const reach = sin(PI * t);
      const time = performance.now() / 1000;
      const px = world(prevX + dx * smooth), pz = world(prevY + dy * smooth);
      const fx = world(foodX), fz = world(foodY);
      const near = clamp(1 - Math.hypot(px - fx, pz - fz) / cell, 0, 1);
      const sideX = cos(yaw), sideZ = -sin(yaw);
      hero.position.set(px - sideX * near * 0.32, 0, pz - sideZ * near * 0.32);
      food.position.set(fx + sideX * near * 0.34, 0, fz + sideZ * near * 0.34);
      food.rotation.y = yaw;
      marker.position.y = 0.757 + sin(time * 3.6) * 0.047;
      const prior = frame.prevHand ?? previousHand;
      const swallow = action === 2 && prior >= 0;
      const pickup = (action === 0 || action === 1) && hand >= 0 && prior < 0;
      const release = action === 3 && prior >= 0;
      const bite = swallow ? sin(PI * min(t / 0.87, 1)) : 0;
      const bend = pickup || release ? reach : 0;
      hero.rotation.y = walking ? Math.atan2(dx, dy) : 0.65 + bend * 0.83;
      body.position.y = 0.443 + abs(stride) * 0.061 - bend * 0.073;
      body.rotation.x = bend * 0.41 + (walking ? abs(stride) * 0.07 : 0);
      head.rotation.x = -0.11 + bend * 0.17 - bite * 0.23 + sin(time * 2.7) * 0.021;
      head.rotation.y = 0.066 * sin(time * 1.6);
      legs[0].rotation.x = stride * 0.57 - body.rotation.x;
      legs[1].rotation.x = -stride * 0.57 - body.rotation.x;
      arms[0].rotation.x = -stride * 0.51 + bend * 0.39;
      arms[0].rotation.z = -0.12;
      const carried = (swallow && t < 0.48) || (release && t < 0.55) ? prior : hand;
      arms[1].rotation.x = swallow ? -1.15 * (1 - smooth) - 1.39 * bite :
        carried >= 0 ? -1.22 + bend * 0.74 : stride * 0.51 - bend * 0.38;
      arms[1].rotation.z = 0.14 - bite * 0.65;
      head.rotation.z = 0.21 * rest;
      for (const eye of eyes) {
        eye.position.z = 0.303 + 0.006 * rest;
        eye.scale.set(0.026 + rest * 0.023, 0.046 - rest * 0.038, 0.022 - rest * 0.013);
      }
      legs[0].rotation.z = -0.35 * rest;
      legs[1].rotation.z = 0.35 * rest;
      snooze.visible = rest > 0.8;
      if (rest) {
        const sit = rest * PI / 2;
        hero.rotation.y += (0.65 - hero.rotation.y) * rest;
        body.position.y -= 0.335 * (1 - cos(sit));
        body.rotation.x += 0.1 * rest;
        head.rotation.x += 0.21 * rest;
        for (const leg of legs) leg.rotation.x -= sit + 0.1 * rest;
        for (const arm of arms) {
          arm.rotation.x += (-1.02 - arm.rotation.x) * rest;
          arm.rotation.z += (-arm.position.x * 1.35 - arm.rotation.z) * rest;
        }
        snooze.position.copy(hero.position);
        snooze.position.y = 1.19 + 0.045 * sin(time * 2);
        snooze.quaternion.copy(camera.quaternion);
      }
      held.forEach((g, i) => {
        g.visible = i === carried && (!pickup || t >= 0.4);
        g.scale.setScalar(0.78 * (swallow ? clamp((0.48 - t) * 8, 0, 1) : 1));
      });
      renderer.render(scene, camera);
    }
    function show(next) {
      if (disposed) return;
      if (frame && next.step !== frame.step) previousHand = frame.hand;
      frame = { ...next };
      draw();
    }
    function resize() {
      if (disposed) return;
      const width = container.clientWidth, height = container.clientHeight;
      if (!width || !height) return;
      aspect = width / height;
      renderer.setPixelRatio(min(window.devicePixelRatio || 1, 2));
      renderer.setSize(width, height, false);
      positionCamera();
      draw();
    }
    const pointers = new Map();
    function pointerDown(event) {
      if (event.button !== 0) return;
      pointers.set(event.pointerId, event);
      canvas.setPointerCapture(event.pointerId);
      canvas.style.cursor = 'grabbing';
    }
    function pointerUp(event) {
      pointers.delete(event.pointerId);
      if (!pointers.size) canvas.style.cursor = 'grab';
    }
    function pointerMove(event) {
      const last = pointers.get(event.pointerId);
      if (!last) return;
      pointers.set(event.pointerId, event);
      if (pointers.size === 1) {
        yaw -= (event.clientX - last.clientX) * 0.009;
        pitch = clamp(pitch + (event.clientY - last.clientY) * 0.006, 0.36, 1.34);
      } else {
        const partner = [...pointers.values()].find(p => p.pointerId !== event.pointerId);
        const distance = p => Math.hypot(partner.clientX - p.clientX, partner.clientY - p.clientY);
        zoom = clamp(zoom * distance(event) / max(1, distance(last)), 0.75, 2.6);
      }
      positionCamera();
      draw();
    }
    function wheel(event) {
      event.preventDefault();
      zoom = clamp(zoom * Math.exp(-event.deltaY * (event.deltaMode ? 0.04 : 0.0012)), 0.75, 2.6);
      positionCamera();
      draw();
    }
    const observer = new ResizeObserver(resize);
    observer.observe(container);
    const handlers = { pointerdown: pointerDown, pointermove: pointerMove, pointerup: pointerUp,
      pointercancel: pointerUp, lostpointercapture: pointerUp, wheel };
    for (const [name, handler] of Object.entries(handlers)) {
      canvas.addEventListener(name, handler, { passive: false });
    }
    resize();
    function dispose() {
      if (disposed) return;
      disposed = true;
      observer.disconnect();
      for (const [name, handler] of Object.entries(handlers)) canvas.removeEventListener(name, handler);
      pointers.clear();
      scene.traverse(m => { if (m.isInstancedMesh) m.dispose(); });
      geometries.forEach(g => g.dispose());
      materials.forEach(m => m.dispose());
      sun.shadow.dispose();
      renderer.dispose();
      canvas.remove();
    }
    return { show, resize, dispose };
  };
})();
