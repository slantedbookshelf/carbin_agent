/* Draw the confirmed navigation geometry or a schematic of the stop order. */
(() => {
  const canvas = document.querySelector("#route-map");
  const context = canvas?.getContext("2d");
  if (!context) return;

  const style = getComputedStyle(canvas);
  const routeColor = style.getPropertyValue("--accent").trim();
  const labelColor = style.getPropertyValue("--text").trim();
  const routeOutline = "#0e1622";
  const blockColors = ["#23303e", "#202936", "#263545", "#222e3b", "#243240", "#202b37", "#283747"];
  const source = document.querySelector("#map-source");
  let trip = null;
  let navigation = null;

  function line(points, color, width) {
    context.beginPath();
    context.moveTo(...points[0]);
    for (let index = 1; index < points.length; index++) context.lineTo(...points[index]);
    context.strokeStyle = color;
    context.lineWidth = width;
    context.stroke();
  }

  function neighborhood(width, height, angle, cellX, cellY, area) {
    context.save();
    context.beginPath();
    context.rect(...area);
    context.clip();
    context.translate(width / 2, height / 2);
    context.rotate(angle);
    for (let x = -width; x < width; x += cellX) {
      for (let y = -height; y < height; y += cellY) {
        const index = Math.abs(Math.floor(x / cellX) * 13 + Math.floor(y / cellY) * 7) % blockColors.length;
        context.fillStyle = blockColors[index];
        context.fillRect(x + 2, y + 2, cellX - 4, cellY - 4);
        if ((index === 1 || index === 5) && cellX > 27) {
          context.strokeStyle = "#354658";
          context.lineWidth = 1;
          context.strokeRect(x + 6, y + 6, cellX - 12, cellY - 12);
        }
      }
    }
    context.restore();
  }

  function drawNetwork(width, height) {
    const shade = context.createLinearGradient(0, height, width, 0);
    shade.addColorStop(0, "#182331");
    shade.addColorStop(1, "#26364a");
    context.fillStyle = shade;
    context.fillRect(0, 0, width, height);
    const scale = Math.max(.66, Math.min(width / 690, 1.35));
    neighborhood(width, height, -.24, 34 * scale, 24 * scale, [0, 0, width * .61, height]);
    neighborhood(width, height, .16, 42 * scale, 25 * scale, [width * .55, 0, width * .45, height]);

    const road = (coords, wide, color) => {
      const points = coords.map(([x, y]) => [x * width, y * height]);
      line(points, "#17212d", wide + 3);
      line(points, color, wide);
    };
    context.lineCap = "round";
    context.lineJoin = "round";
    road([[.03, 1.09], [.21, .86], [.34, .79], [.40, .67], [.48, .60], [.54, .43], [.63, .38], [.75, .13], [.88, -.02]], 12, "#40556d");
    road([[-.05, .43], [.12, .45], [.28, .54], [.41, .54], [.50, .44], [.64, .44], [.71, .38], [.83, .39], [1.03, .51]], 9, "#40556d");
    road([[.12, -.04], [.21, .13], [.24, .36], [.34, .51], [.48, .73], [.59, .77], [.70, 1.02]], 6, "#3b4e63");
    road([[-.05, .79], [.23, .69], [.32, .58], [.44, .57], [.51, .55], [.60, .51], [.69, .50], [.78, .35], [1.04, .28]], 5, "#465a70");
    road([[.63, -.04], [.64, .17], [.72, .24], [.86, .28], [.90, .46], [.96, .57], [1.02, .74]], 6, "#3c5066");
    road([[.53, 1.03], [.56, .87], [.65, .72], [.75, .65], [.89, .62], [1.02, .58]], 6, "#35475c");
    road([[-.01, .25], [.18, .28], [.33, .25], [.45, .26], [.58, .18], [.69, .14], [1.01, -.03]], 4, "#394b60");
  }

  function pointAlong(points, fraction) {
    const lengths = points.slice(1).map(([x, y], index) => (
      Math.hypot(x - points[index][0], y - points[index][1])
    ));
    let target = lengths.reduce((total, length) => total + length, 0) * fraction;
    for (const [index, length] of lengths.entries()) {
      if (target <= length) {
        const [startX, startY] = points[index];
        const [endX, endY] = points[index + 1];
        return [
          startX + (endX - startX) * target / length,
          startY + (endY - startY) * target / length,
        ];
      }
      target -= length;
    }
    return points[points.length - 1];
  }

  function drawMarker([x, y], radius, completed) {
    context.beginPath();
    context.arc(x, y, radius, 0, Math.PI * 2);
    context.fillStyle = completed ? routeColor : routeOutline;
    context.fill();
    context.strokeStyle = routeColor;
    context.lineWidth = 2;
    context.stroke();
  }

  function drawSchematicRoute(width, height) {
    if (!trip?.stops?.length || trip.status === "cancelled") return;
    const route = [
      [.17, .66], [.23, .65], [.32, .58], [.46, .57], [.60, .51], [.69, .50], [.78, .35], [.87, .32],
    ].map(([x, y]) => [x * width, y * height]);
    line(route, routeOutline, 12);
    if (trip.applied_revision == null) context.setLineDash([6, 6]);
    line(route, routeColor, 4);
    context.setLineDash([]);

    const completed = trip.completed?.length || 0;
    const visibleStops = Math.min(trip.stops.length, 12);
    for (let stop = 0; stop <= visibleStops; stop++) {
      drawMarker(pointAlong(route, stop / visibleStops), stop === visibleStops ? 7 : 5, stop <= completed);
    }
  }

  function isPosition(value) {
    return Array.isArray(value) && Number.isFinite(value[0]) && Number.isFinite(value[1]) &&
      Math.abs(value[0]) <= 180 && Math.abs(value[1]) <= 90;
  }

  function routeProjection(points, width, height) {
    let [west, south] = points[0];
    let east = west;
    let north = south;
    for (const [longitude, latitude] of points) {
      west = Math.min(west, longitude);
      east = Math.max(east, longitude);
      south = Math.min(south, latitude);
      north = Math.max(north, latitude);
    }
    if (west === east && south === north) return null;

    const centerLongitude = (west + east) / 2;
    const centerLatitude = (south + north) / 2;
    const longitudeFactor = Math.cos(centerLatitude * Math.PI / 180);
    const paddedWidth = width - Math.min(88, width * .28);
    const top = Math.min(65, height * .26);
    const bottom = Math.min(90, height * .36);
    const paddedHeight = height - top - bottom;
    const scale = Math.min(
      west === east ? Infinity : paddedWidth / ((east - west) * longitudeFactor),
      south === north ? Infinity : paddedHeight / (north - south),
    );
    return ([longitude, latitude]) => [
      width / 2 + (longitude - centerLongitude) * longitudeFactor * scale,
      top + paddedHeight / 2 - (latitude - centerLatitude) * scale,
    ];
  }

  function drawRouteGrid(width, height) {
    const shade = context.createLinearGradient(0, height, width, 0);
    shade.addColorStop(0, "#16212f");
    shade.addColorStop(1, "#212e3f");
    context.fillStyle = shade;
    context.fillRect(0, 0, width, height);
    for (let x = 20; x < width; x += 40) line([[x, 0], [x, height]], "#304158", 1);
    for (let y = 20; y < height; y += 40) line([[0, y], [width, y]], "#304158", 1);
  }

  function drawPlaceLabel([x, y], name, offset, width) {
    if (!name) return;
    context.font = '600 11px "Microsoft YaHei UI", system-ui, sans-serif';
    const maxWidth = Math.min(180, width / 2);
    const textWidth = Math.min(maxWidth, context.measureText(name).width);
    const left = Math.max(8, Math.min(x - textWidth / 2, width - textWidth - 8));
    context.lineJoin = "round";
    context.strokeStyle = routeOutline;
    context.lineWidth = 4;
    context.strokeText(name, left, y + offset, maxWidth);
    context.fillStyle = labelColor;
    context.fillText(name, left, y + offset, maxWidth);
  }

  function drawGeographicRoute(width, height) {
    if (navigation?.source !== "amap" || !Array.isArray(navigation.polyline)) return false;
    const points = navigation.polyline.filter(isPosition);
    if (points.length < 2) return false;

    const stations = (navigation.locations || []).filter((place) => isPosition(place?.location));
    const project = routeProjection([...points, ...stations.map((place) => place.location)], width, height);
    if (!project) return false;

    drawRouteGrid(width, height);
    context.lineJoin = "round";
    context.lineCap = "round";
    const route = points.map(project);
    line(route, routeOutline, 10);
    line(route, routeColor, 4);

    const start = stations[0] || { location: points[0], name: trip.origin };
    const finish = stations.length > 1 ? stations.at(-1) : { location: points.at(-1), name: trip.stops.at(-1) };
    const completed = Math.max(0, trip.completed.length + stations.length - 1 - trip.stops.length);
    stations.slice(1, -1).forEach((station, index) => drawMarker(project(station.location), 4, index < completed));
    const startPoint = project(start.location);
    const finishPoint = project(finish.location);
    drawMarker(startPoint, 5, true);
    drawMarker(finishPoint, 7, trip.status === "completed");
    drawPlaceLabel(startPoint, start.name, -12, width);
    drawPlaceLabel(finishPoint, finish.name, 22, width);
    return true;
  }

  function resizeAndPaint() {
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    const geographic = drawGeographicRoute(width, height);
    if (!geographic) {
      drawNetwork(width, height);
      drawSchematicRoute(width, height);
    }
    canvas.parentElement.dataset.view = geographic ? "geometry" : "schematic";
    const attribution = geographic ? "路线数据 · 高德地图" : "路线示意";
    if (source.textContent !== attribution) source.textContent = attribution;
  }

  let previousRoute = "";
  window.renderRouteMap = (value, route) => {
    const routeKey = JSON.stringify(value && [
      value.revision, value.applied_revision, value.status, value.stops, value.completed,
      route,
    ]);
    if (routeKey === previousRoute) return;
    previousRoute = routeKey;
    trip = value;
    navigation = route;
    resizeAndPaint();
  };
  new ResizeObserver(resizeAndPaint).observe(canvas);
  resizeAndPaint();
})();
